package bigcache

import (
	"context"
	"sync"
	"testing"
	"time"
)

// blockingHasher blocks the first Sum64 call until released. It lets a test
// pin a single cache operation in-flight so the close barrier can be observed.
type blockingHasher struct {
	entered chan struct{}
	release chan struct{}
	once    sync.Once
}

func newBlockingHasher() *blockingHasher {
	return &blockingHasher{
		entered: make(chan struct{}),
		release: make(chan struct{}),
	}
}

func (h *blockingHasher) Sum64(string) uint64 {
	h.once.Do(func() { close(h.entered) })
	<-h.release
	return 0
}

func waitForClose(t *testing.T, cache *BigCache) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for !cache.IsClosed() {
		if time.Now().After(deadline) {
			t.Fatal("cache did not reach the closed state in time")
		}
		time.Sleep(time.Millisecond)
	}
}

// TestCloseIsTerminalForEveryEntryPoint walks the fixed sequence: write before
// close, then close, then every entry point must report the same terminal
// state and must not mutate the cache.
func TestCloseIsTerminalForEveryEntryPoint(t *testing.T) {
	t.Parallel()

	cache, err := New(context.Background(), Config{
		Shards:             4,
		LifeWindow:         time.Minute,
		MaxEntriesInWindow: 10,
		MaxEntrySize:       256,
		StatsEnabled:       true,
	})
	noError(t, err)

	// Values, TTL and stats behave normally before close.
	noError(t, cache.Set("key", []byte("value")))
	value, err := cache.Get("key")
	noError(t, err)
	assertEqual(t, []byte("value"), value)

	_, _, err = cache.GetWithInfo("key")
	noError(t, err)
	assertEqual(t, int64(2), cache.Stats().Hits)
	assertEqual(t, uint32(2), cache.KeyMetadata("key").RequestCount)
	assertEqual(t, 1, cache.Len())

	internalEntriesBefore := countInternalEntries(cache)

	noError(t, cache.Close())

	// Every error-returning entry point reports the same sentinel.
	assertEqual(t, ErrCacheClosed, cache.Set("key", []byte("other")))
	assertEqual(t, ErrCacheClosed, cache.Append("key", []byte("other")))
	assertEqual(t, ErrCacheClosed, cache.Delete("key"))
	assertEqual(t, ErrCacheClosed, cache.Reset())
	assertEqual(t, ErrCacheClosed, cache.ResetStats())
	_, err = cache.Get("key")
	assertEqual(t, ErrCacheClosed, err)
	_, _, err = cache.GetWithInfo("key")
	assertEqual(t, ErrCacheClosed, err)

	// Value-only entry points expose the closed boundary as their zero state.
	assertEqual(t, 0, cache.Len())
	assertEqual(t, 0, cache.Capacity())
	assertEqual(t, Stats{}, cache.Stats())
	assertEqual(t, Metadata{}, cache.KeyMetadata("key"))

	// The failed calls above did not mutate or clear the cache.
	assertEqual(t, internalEntriesBefore, countInternalEntries(cache))

	// Repeated and concurrent closes stay idempotent.
	noError(t, cache.Close())
	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			closeErr := cache.Close()
			noError(t, closeErr)
		}()
	}
	wg.Wait()
}

// TestCloseWaitsForInFlightOperations pins one operation in flight and checks
// that Close does not return before it finishes, while new operations are
// already rejected.
func TestCloseWaitsForInFlightOperations(t *testing.T) {
	t.Parallel()

	hasher := newBlockingHasher()
	cache, err := New(context.Background(), Config{
		Shards:             1,
		LifeWindow:         time.Minute,
		MaxEntriesInWindow: 10,
		MaxEntrySize:       256,
		Hasher:             hasher,
	})
	noError(t, err)

	// This Set blocks inside the hasher, holding the close barrier.
	setDone := make(chan error, 1)
	go func() {
		setDone <- cache.Set("in-flight", []byte("value"))
	}()
	<-hasher.entered

	closeDone := make(chan error, 1)
	go func() {
		closeDone <- cache.Close()
	}()

	// Close must not have returned while the operation is still in flight.
	select {
	case <-closeDone:
		t.Fatal("Close returned while an operation was still in flight")
	case <-time.After(50 * time.Millisecond):
	}

	// Operations started after Close began are rejected immediately and never
	// reach a shard.
	assertEqual(t, ErrCacheClosed, cache.Set("after-close", []byte("value")))

	close(hasher.release)
	noError(t, <-setDone)
	noError(t, <-closeDone)

	// The admitted write completed, and the rejected one left no trace.
	assertEqual(t, 1, countInternalEntries(cache))
	assertEqual(t, ErrCacheClosed, cache.Delete("after-close"))
}

// TestIteratorStopsAtClose checks that an iterator opened before Close cannot
// cross the boundary nor observe a post-close write.
func TestIteratorStopsAtClose(t *testing.T) {
	t.Parallel()

	cache, err := New(context.Background(), Config{
		Shards:             1,
		LifeWindow:         time.Minute,
		MaxEntriesInWindow: 10,
		MaxEntrySize:       256,
	})
	noError(t, err)
	noError(t, cache.Set("key", []byte("value")))

	iterator := cache.Iterator()
	if !iterator.SetNext() {
		t.Fatal("iterator should yield the pre-close entry")
	}
	info, err := iterator.Value()
	noError(t, err)
	assertEqual(t, "key", info.Key())

	noError(t, cache.Close())

	// The old iterator terminates instead of yielding more entries.
	if iterator.SetNext() {
		t.Fatal("iterator crossed the close boundary")
	}
	_, err = iterator.Value()
	assertEqual(t, ErrInvalidIteratorState, err)

	// A post-close write is rejected, so there is nothing to observe anyway.
	assertEqual(t, ErrCacheClosed, cache.Set("late", []byte("value")))

	// An iterator created after Close yields nothing.
	fresh := cache.Iterator()
	if fresh.SetNext() {
		t.Fatal("iterator created after Close yielded an entry")
	}
	_, err = fresh.Value()
	assertEqual(t, ErrInvalidIteratorState, err)
}

// TestContextCancelClosesCache checks that context cancellation uses the same
// terminal lifecycle as Close.
func TestContextCancelClosesCache(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(context.Background())
	cache, err := New(ctx, Config{
		Shards:             1,
		LifeWindow:         time.Minute,
		MaxEntriesInWindow: 10,
		MaxEntrySize:       256,
	})
	noError(t, err)
	noError(t, cache.Set("key", []byte("value")))

	cancel()
	waitForClose(t, cache)

	assertEqual(t, ErrCacheClosed, cache.Set("key", []byte("other")))
	_, err = cache.Get("key")
	assertEqual(t, ErrCacheClosed, err)

	// Closing again after the context-driven close is still a no-op.
	noError(t, cache.Close())
}

// TestContextAlreadyCancelledIsClosedAtConstruction checks that a cache built
// from an already cancelled context starts in the terminal closed state.
func TestContextAlreadyCancelledIsClosedAtConstruction(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	cache, err := New(ctx, Config{
		Shards:             1,
		LifeWindow:         time.Minute,
		MaxEntriesInWindow: 10,
		MaxEntrySize:       256,
	})
	noError(t, err)

	if !cache.IsClosed() {
		t.Fatal("cache constructed with a cancelled context should be closed")
	}
	assertEqual(t, ErrCacheClosed, cache.Set("key", []byte("value")))
	_, err = cache.Get("key")
	assertEqual(t, ErrCacheClosed, err)
	noError(t, cache.Close())
}

// TestFailedRetryDoesNotReactivateCache checks that retrying a rejected write
// after Close never re-opens the cache.
func TestFailedRetryDoesNotReactivateCache(t *testing.T) {
	t.Parallel()

	cache, err := New(context.Background(), Config{
		Shards:             1,
		LifeWindow:         time.Minute,
		MaxEntriesInWindow: 10,
		MaxEntrySize:       256,
	})
	noError(t, err)
	noError(t, cache.Set("key", []byte("value")))
	noError(t, cache.Close())

	for i := 0; i < 3; i++ {
		assertEqual(t, ErrCacheClosed, cache.Set("key", []byte("retry")))
		assertEqual(t, ErrCacheClosed, cache.Append("key", []byte("retry")))
		assertEqual(t, ErrCacheClosed, cache.Reset())
		_, err = cache.Get("key")
		assertEqual(t, ErrCacheClosed, err)
		assertEqual(t, ErrCacheClosed, cache.Delete("key"))
	}

	assertEqual(t, 1, countInternalEntries(cache))
}

func countInternalEntries(cache *BigCache) int {
	var total int
	for _, shard := range cache.shards {
		_, count := shard.copyHashedKeys()
		total += count
	}
	return total
}
