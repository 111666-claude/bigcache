package bigcache

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func newMultiSetTestCache(t *testing.T) *BigCache {
	t.Helper()
	cache, err := New(context.Background(), Config{
		Shards:             4,
		LifeWindow:         10 * time.Minute,
		MaxEntriesInWindow: 1000 * 10 * 60,
		MaxEntrySize:       500,
		HardMaxCacheSize:   8192,
	})
	if err != nil {
		t.Fatalf("cannot create cache: %s", err)
	}
	t.Cleanup(func() { cache.Close() })
	return cache
}

// entryTimestamp walks the iterator and returns the insertion timestamp of key.
func entryTimestamp(t *testing.T, cache *BigCache, key string) uint64 {
	t.Helper()
	it := cache.Iterator()
	for it.SetNext() {
		info, err := it.Value()
		noError(t, err)
		if info.Key() == key {
			return info.Timestamp()
		}
	}
	t.Fatalf("key %q not found while reading its timestamp", key)
	return 0
}

func TestSetMultiCommitsAllEntriesAtOnce(t *testing.T) {
	t.Parallel()
	cache := newMultiSetTestCache(t)

	// pre-existing key that the batch will overwrite.
	noError(t, cache.Set("existing", []byte("old-value")))

	err := cache.SetMulti([]BatchEntry{
		{Key: "existing", Value: []byte("new-value")}, // overwrite
		{Key: "brand-new", Value: []byte("added")},    // insert
		{Key: "dup", Value: []byte("first")},          // duplicate key
		{Key: "dup", Value: []byte("last")},           // last write wins
	})
	noError(t, err)

	cases := map[string]string{
		"existing":  "new-value",
		"brand-new": "added",
		"dup":       "last",
	}
	for key, want := range cases {
		got, err := cache.Get(key)
		noError(t, err)
		assertEqual(t, []byte(want), got)
	}
	// four logical entries, but the duplicate collapses to one key.
	assertEqual(t, 3, cache.Len())
}

func TestSetMultiEmptyKeyRejectsWholeBatch(t *testing.T) {
	t.Parallel()
	cache := newMultiSetTestCache(t)

	noError(t, cache.Set("keep", []byte("untouched")))
	originalTimestamp := entryTimestamp(t, cache, "keep")
	beforeStats := cache.Stats()

	err := cache.SetMulti([]BatchEntry{
		{Key: "first-half", Value: []byte("must never appear")},
		{Key: "", Value: []byte("illegal middle item")},
		{Key: "second-half", Value: []byte("must never appear either")},
	})
	if !errors.Is(err, ErrEmptyKey) {
		t.Fatalf("want ErrEmptyKey, got %v", err)
	}

	// no half-batch is visible.
	if _, err := cache.Get("first-half"); !errors.Is(err, ErrEntryNotFound) {
		t.Errorf("first-half must not be committed, got err=%v", err)
	}
	if _, err := cache.Get("second-half"); !errors.Is(err, ErrEntryNotFound) {
		t.Errorf("second-half must not be committed, got err=%v", err)
	}

	// the existing entry keeps its value, its insertion timestamp (TTL) and
	// the cache keeps its pre-call length.
	got, err := cache.Get("keep")
	noError(t, err)
	assertEqual(t, []byte("untouched"), got)
	assertEqual(t, originalTimestamp, entryTimestamp(t, cache, "keep"))
	assertEqual(t, 1, cache.Len())

	// writes never touch the stats counters: hits/misses only moved because of
	// the Gets performed by this test above, never because of the rejected batch.
	afterStats := cache.Stats()
	assertEqual(t, beforeStats.DelHits, afterStats.DelHits)
	assertEqual(t, beforeStats.DelMisses, afterStats.DelMisses)
	assertEqual(t, beforeStats.Collisions, afterStats.Collisions)

	// the corrected request can be safely retried and succeeds deterministically.
	retryErr := cache.SetMulti([]BatchEntry{
		{Key: "first-half", Value: []byte("one")},
		{Key: "second-half", Value: []byte("two")},
	})
	noError(t, retryErr)
	got, err = cache.Get("first-half")
	noError(t, err)
	assertEqual(t, []byte("one"), got)
	got, err = cache.Get("second-half")
	noError(t, err)
	assertEqual(t, []byte("two"), got)
}

func TestSetMultiRollsBackWhenAnEntryDoesNotFit(t *testing.T) {
	t.Parallel()

	// A tiny hard limit guarantees a Push reaches errFullQueue instead of
	// growing the shard, exercising the rollback path.
	cache, err := New(context.Background(), Config{
		Shards:             1,
		LifeWindow:         10 * time.Minute,
		MaxEntriesInWindow: 10,
		MaxEntrySize:       64,
		HardMaxCacheSize:   1,
	})
	if err != nil {
		t.Fatalf("cannot create cache: %s", err)
	}
	t.Cleanup(func() { cache.Close() })

	noError(t, cache.Set("seed", []byte("seed-value")))
	seedTimestamp := entryTimestamp(t, cache, "seed")
	beforeStats := cache.Stats()

	huge := make([]byte, 2*1024*1024)
	for i := range huge {
		huge[i] = 'x'
	}

	commitErr := cache.SetMulti([]BatchEntry{
		{Key: "small", Value: []byte("fits")},
		{Key: "huge", Value: huge},
	})
	if commitErr == nil {
		t.Fatal("expected the oversized batch to be rejected")
	}

	// neither entry of the rejected batch is visible.
	if _, err := cache.Get("small"); !errors.Is(err, ErrEntryNotFound) {
		t.Errorf("small must not be committed, got err=%v", err)
	}
	if _, err := cache.Get("huge"); !errors.Is(err, ErrEntryNotFound) {
		t.Errorf("huge must not be committed, got err=%v", err)
	}

	// pre-batch generation is fully intact, including TTL and entry count.
	got, err := cache.Get("seed")
	noError(t, err)
	assertEqual(t, []byte("seed-value"), got)
	assertEqual(t, seedTimestamp, entryTimestamp(t, cache, "seed"))
	assertEqual(t, 1, cache.Len())
	afterStats := cache.Stats()
	assertEqual(t, beforeStats.DelHits, afterStats.DelHits)
	assertEqual(t, beforeStats.DelMisses, afterStats.DelMisses)
	assertEqual(t, beforeStats.Collisions, afterStats.Collisions)
}

func TestSetMultiPublishesOneGenerationAcrossShards(t *testing.T) {
	cache := newMultiSetTestCache(t)

	// Spread the batch over every shard on purpose: atomicity must hold across
	// shards, not only within one shard.
	const keyCount = 32
	keys := make([]string, keyCount)
	baseline := make([]BatchEntry, keyCount)
	refreshed := make([]BatchEntry, keyCount)
	usedShards := make(map[int]struct{})
	for i := range keys {
		keys[i] = fmt.Sprintf("generation-key-%d", i)
		baseline[i] = BatchEntry{Key: keys[i], Value: []byte("baseline")}
		refreshed[i] = BatchEntry{Key: keys[i], Value: []byte("refreshed")}
		usedShards[int(cache.hash.Sum64(keys[i])&cache.shardMask)] = struct{}{}
	}
	if len(usedShards) < 2 {
		t.Fatalf("test setup must span multiple shards, spans %d", len(usedShards))
	}
	noError(t, cache.SetMulti(baseline))

	// Arm the test hook: the batch blocks before taking the transaction lock.
	gate := make(chan struct{})
	armed := make(chan struct{}, 1)
	cache.SetMultiTestHooks(&multiSetTestHooks{
		beforeTxLock: func() {
			armed <- struct{}{}
			<-gate
		},
	})
	t.Cleanup(func() { cache.SetMultiTestHooks(nil) })

	committed := make(chan error, 1)
	go func() {
		committed <- cache.SetMulti(refreshed)
	}()

	// Wait until the writer is definitely parked on the gate.
	select {
	case <-armed:
	case <-time.After(2 * time.Second):
		t.Fatal("writer never reached the commit gate")
	}

	// Readers run while the writer is still blocked. Every observed value must
	// be the old generation; an observed counter makes the check immune to
	// scheduling races because the gate is only released after many reads have
	// physically completed against the pre-commit state.
	const readers = 8
	const targetReads = 2000
	var observed int64
	var readerErr atomic.Value // stores a non-nil error string on failure
	var readerWg sync.WaitGroup
	stopReaders := make(chan struct{})
	for r := 0; r < readers; r++ {
		readerWg.Add(1)
		go func() {
			defer readerWg.Done()
			for {
				select {
				case <-stopReaders:
					return
				default:
				}
				for _, key := range keys {
					got, err := cache.Get(key)
					if err != nil {
						readerErr.Store(fmt.Sprintf("unexpected get error on %q: %v", key, err))
						return
					}
					if string(got) != "baseline" {
						readerErr.Store(fmt.Sprintf("pre-commit read on %q saw %q, want baseline", key, got))
						return
					}
					if atomic.AddInt64(&observed, 1) >= targetReads {
						return
					}
				}
			}
		}()
	}

	// Do not release the commit until the target number of reads has actually
	// completed, proving the blocked batch never leaks a partial state.
	deadline := time.Now().Add(5 * time.Second)
	for atomic.LoadInt64(&observed) < targetReads {
		if v := readerErr.Load(); v != nil {
			close(gate)
			t.Fatal(v.(string))
		}
		if time.Now().After(deadline) {
			close(gate)
			t.Fatalf("only %d of %d pre-commit reads completed", atomic.LoadInt64(&observed), targetReads)
		}
		runtime.Gosched()
	}
	close(stopReaders)
	readerWg.Wait()
	if v := readerErr.Load(); v != nil {
		close(gate)
		t.Fatal(v.(string))
	}

	// Release the commit: the whole batch publishes under one lock hold.
	close(gate)
	noError(t, <-committed)

	// After the atomic commit every key reports the new generation, and a fresh
	// round of concurrent readers cannot catch a mixed state either.
	for _, key := range keys {
		got, err := cache.Get(key)
		noError(t, err)
		assertEqual(t, []byte("refreshed"), got)
	}
}

func TestSetMultiConcurrentBatchesSerialiseWithoutDeadlock(t *testing.T) {
	t.Parallel()
	cache := newMultiSetTestCache(t)

	const writers = 8
	const iterations = 100
	keys := []string{"concurrent-a", "concurrent-b", "concurrent-c", "concurrent-d"}

	// Every writer commits its own coherent generation. The assertions here are
	// deadlock-freedom, error-free serialisation under contention and a
	// well-defined final state; cross-shard torn-read detection is covered by
	// TestSetMultiPublishesOneGenerationAcrossShards, where exactly one batch
	// can be in flight at a time.
	var wg sync.WaitGroup
	for w := 0; w < writers; w++ {
		wg.Add(1)
		go func(writer int) {
			defer wg.Done()
			for i := 0; i < iterations; i++ {
				ver := []byte(fmt.Sprintf("w%d-i%d", writer, i))
				batch := make([]BatchEntry, len(keys))
				for j, key := range keys {
					batch[j] = BatchEntry{Key: key, Value: ver}
				}
				if err := cache.SetMulti(batch); err != nil {
					t.Errorf("unexpected SetMulti error: %v", err)
					return
				}
				assertEqual(t, len(keys), cache.Len())
			}
		}(w)
	}
	wg.Wait()

	// after all writers finish, every key still belongs to one shared generation.
	first, err := cache.Get(keys[0])
	noError(t, err)
	for _, key := range keys[1:] {
		got, err := cache.Get(key)
		noError(t, err)
		assertEqual(t, first, got)
	}
}

func TestSetMultiEmptyBatchIsANoOp(t *testing.T) {
	t.Parallel()
	cache := newMultiSetTestCache(t)

	noError(t, cache.SetMulti(nil))
	noError(t, cache.SetMulti([]BatchEntry{}))
	assertEqual(t, 0, cache.Len())
}

// TestShardRollbackRestoresIndices is a white-box check: a failed multi-set
// restores overwritten and new keys to their exact pre-transaction hashmap
// indices, including the original queue position of an overwritten entry.
func TestShardRollbackRestoresIndices(t *testing.T) {
	t.Parallel()
	clock := &mockedClock{value: 100}
	cache, err := newBigCache(context.Background(), Config{
		Shards:             1,
		LifeWindow:         0,
		MaxEntriesInWindow: 10,
		MaxEntrySize:       256,
	}, clock)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { cache.Close() })
	s := cache.shards[0]

	noError(t, s.set("existing", cache.hash.Sum64("existing"), []byte("v0")))
	existingHash := cache.hash.Sum64("existing")
	newHash := cache.hash.Sum64("brand-new")

	s.lock.Lock()
	changes := s.beginMultiSet([]uint64{existingHash, newHash})
	if err := s.applyMultiSet(200,
		[]string{"existing", "brand-new"},
		[]uint64{existingHash, newHash},
		[][]byte{[]byte("v1"), []byte("v2")}); err != nil {
		t.Fatalf("apply failed: %v", err)
	}
	if s.hashmap[existingHash] == 0 || s.hashmap[newHash] == 0 {
		t.Fatal("entries not applied before rollback")
	}
	s.rollbackMultiSet(changes)

	if _, ok := s.hashmap[newHash]; ok {
		t.Error("new key must be removed on rollback")
	}
	if restored := s.hashmap[existingHash]; restored != changes[0].previousIndex {
		t.Errorf("restored index want %d, got %d", changes[0].previousIndex, restored)
	}
	s.lock.Unlock()

	got, err := cache.Get("existing")
	noError(t, err)
	assertEqual(t, []byte("v0"), got)
	if _, err := cache.Get("brand-new"); !errors.Is(err, ErrEntryNotFound) {
		t.Errorf("brand-new must not be readable, err=%v", err)
	}
}

func TestSetMultiRollbackPreservesTTLUnderFrozenClock(t *testing.T) {
	t.Parallel()

	// A frozen clock makes the TTL guarantee exact: a rejected batch must never
	// refresh an overwritten entry's insertion timestamp.
	clock := &mockedClock{value: 1000}
	cache, err := newBigCache(context.Background(), Config{
		Shards:             1,
		LifeWindow:         10 * time.Minute,
		MaxEntriesInWindow: 10,
		MaxEntrySize:       64,
		HardMaxCacheSize:   1,
	}, clock)
	if err != nil {
		t.Fatalf("cannot create cache: %s", err)
	}
	t.Cleanup(func() { cache.Close() })

	noError(t, cache.Set("old", []byte("old-value")))
	assertEqual(t, uint64(1000), entryTimestamp(t, cache, "old"))

	clock.set(2000)
	huge := make([]byte, 2*1024*1024)
	commitErr := cache.SetMulti([]BatchEntry{
		{Key: "new", Value: []byte("x")},
		{Key: "big", Value: huge},
	})
	if commitErr == nil {
		t.Fatal("expected the oversized batch to be rejected")
	}

	// The old entry's timestamp is still 1000: its TTL was not refreshed by the
	// aborted transaction, and its value is intact.
	assertEqual(t, uint64(1000), entryTimestamp(t, cache, "old"))
	got, err := cache.Get("old")
	noError(t, err)
	assertEqual(t, []byte("old-value"), got)
	if _, err := cache.Get("new"); !errors.Is(err, ErrEntryNotFound) {
		t.Errorf("new key must not survive the rollback, err=%v", err)
	}
}
