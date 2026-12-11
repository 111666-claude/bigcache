package bigcache

import (
	"context"
	"fmt"
	"sync"
	"testing"
	"time"
)

// newGenerationTestCache creates a cache with stats enabled so per-key
// metadata and entry generations can be asserted together.
func newGenerationTestCache(t *testing.T) *BigCache {
	t.Helper()

	cache, err := New(context.Background(), Config{
		Shards:             8,
		LifeWindow:         time.Minute,
		MaxEntriesInWindow: 10,
		MaxEntrySize:       256,
		StatsEnabled:       true,
	})
	if err != nil {
		t.Fatalf("cannot create cache: %v", err)
	}
	t.Cleanup(func() { _ = cache.Close() })

	return cache
}

// keyForShard returns a key whose hash maps to the requested shard.
func keyForShard(cache *BigCache, prefix string, shard int, next *int) string {
	for {
		key := fmt.Sprintf("%s-%d", prefix, *next)
		*next++
		if int(cache.hash.Sum64(key)&cache.shardMask) == shard {
			return key
		}
	}
}

// collectKeys drains an iterator into a set, returning every key it exposed.
func collectKeys(iterator *EntryInfoIterator) map[string]struct{} {
	keys := make(map[string]struct{})
	for iterator.SetNext() {
		current, err := iterator.Value()
		if err != nil {
			continue
		}
		keys[current.Key()] = struct{}{}
	}
	return keys
}

// An iterator that has already returned a pre-reset entry must stop at the
// reset boundary instead of continuing with later shards.
func TestIteratorConsumedBeforeResetStopsAtGenerationBoundary(t *testing.T) {
	t.Parallel()

	cache := newGenerationTestCache(t)
	next := 0
	oldShard0Key := keyForShard(cache, "old", 0, &next)
	goneKey := keyForShard(cache, "old", 5, &next)

	noError(t, cache.Set(oldShard0Key, []byte("old-value")))
	noError(t, cache.Set(goneKey, []byte("gone-value")))

	iterator := cache.Iterator()
	if !iterator.SetNext() {
		t.Fatalf("iterator should expose the pre-reset entry")
	}
	current, err := iterator.Value()
	noError(t, err)
	assertEqual(t, oldShard0Key, current.Key())
	assertEqual(t, []byte("old-value"), current.Value())

	// given a reset that starts a new generation
	noError(t, cache.Reset())

	// and keys written into the new generation, including one reusing the
	// pre-reset key with the same hash
	newShard0Key := keyForShard(cache, "new", 0, &next)
	newShard3Key := keyForShard(cache, "new", 3, &next)
	noError(t, cache.Set(oldShard0Key, []byte("new-value")))
	noError(t, cache.Set(newShard0Key, []byte("new-value")))
	noError(t, cache.Set(newShard3Key, []byte("new-value")))

	// then the old iterator may only terminate
	if iterator.SetNext() {
		t.Fatalf("old iterator returned a key from the new generation")
	}
	current, err = iterator.Value()
	assertEqual(t, ErrIteratorInvalidated, err)
	assertEqual(t, "", current.Key())
	assertEqual(t, 0, len(current.Value()))

	// and repeated calls stay terminated
	if iterator.SetNext() {
		t.Fatalf("invalidated iterator became usable again")
	}

	// and the new generation is observed by a fresh iterator only
	freshKeys := collectKeys(cache.Iterator())
	assertEqual(t, 3, len(freshKeys))
	for _, key := range []string{oldShard0Key, newShard0Key, newShard3Key} {
		if _, ok := freshKeys[key]; !ok {
			t.Fatalf("fresh iterator is missing new-generation key %q", key)
		}
	}

	// and ordinary Get reflects the new generation
	value, err := cache.Get(oldShard0Key)
	noError(t, err)
	assertEqual(t, []byte("new-value"), value)

	// and a key that only existed before the reset stays gone
	_, err = cache.Get(goneKey)
	assertEqual(t, ErrEntryNotFound, err)
}

// An iterator created while the first shard is empty must not lazily pick up
// shards written after a reset.
func TestIteratorCreatedBeforeResetNeverReadsFutureShards(t *testing.T) {
	t.Parallel()

	cache := newGenerationTestCache(t)
	next := 0
	oldShard3Key := keyForShard(cache, "old", 3, &next)
	oldShard5Key := keyForShard(cache, "old", 5, &next)

	// given the first shard is empty when the iterator is created
	noError(t, cache.Set(oldShard3Key, []byte("old-value")))
	noError(t, cache.Set(oldShard5Key, []byte("old-value")))
	iterator := cache.Iterator()

	// when the cache is reset and new keys land in later shards
	noError(t, cache.Reset())
	newShard1Key := keyForShard(cache, "new", 1, &next)
	newShard6Key := keyForShard(cache, "new", 6, &next)
	noError(t, cache.Set(newShard1Key, []byte("new-value")))
	noError(t, cache.Set(newShard6Key, []byte("new-value")))

	// then the pre-reset iterator must not return any of them
	if iterator.SetNext() {
		current, err := iterator.Value()
		noError(t, err)
		t.Fatalf("pre-reset iterator returned post-reset key %q", current.Key())
	}
	_, err := iterator.Value()
	assertEqual(t, ErrIteratorInvalidated, err)
}

// An iterator created before the reset but never advanced still must not
// expose the snapshot it took before the reset.
func TestUnstartedIteratorIsInvalidatedByReset(t *testing.T) {
	t.Parallel()

	cache := newGenerationTestCache(t)
	next := 0
	oldKey := keyForShard(cache, "old", 0, &next)

	noError(t, cache.Set(oldKey, []byte("old-value")))
	iterator := cache.Iterator()

	noError(t, cache.Reset())
	noError(t, cache.Set(oldKey, []byte("new-value")))

	if iterator.SetNext() {
		current, _ := iterator.Value()
		t.Fatalf("unstarted pre-reset iterator returned key %q", current.Key())
	}
	_, err := iterator.Value()
	assertEqual(t, ErrIteratorInvalidated, err)
}

// Reset must restart per-key request counting from zero, while old metadata
// must never leak into the new generation.
func TestResetRestartsKeyMetadataGeneration(t *testing.T) {
	t.Parallel()

	cache := newGenerationTestCache(t)
	next := 0
	key := keyForShard(cache, "key", 2, &next)

	// given a pre-reset key requested three times
	noError(t, cache.Set(key, []byte("old-value")))
	for i := 0; i < 3; i++ {
		_, err := cache.Get(key)
		noError(t, err)
	}
	assertEqual(t, uint32(3), cache.KeyMetadata(key).RequestCount)

	// when the cache is reset repeatedly
	noError(t, cache.Reset())
	noError(t, cache.Reset())

	// then the entry and its metadata are gone and the state is stable
	assertEqual(t, 0, cache.Len())
	assertEqual(t, uint32(0), cache.KeyMetadata(key).RequestCount)
	_, err := cache.Get(key)
	assertEqual(t, ErrEntryNotFound, err)
	assertEqual(t, uint32(0), cache.KeyMetadata(key).RequestCount)

	// and when the key is written again in the new generation
	noError(t, cache.Set(key, []byte("new-value")))
	assertEqual(t, uint32(0), cache.KeyMetadata(key).RequestCount)

	for i := 0; i < 2; i++ {
		value, err := cache.Get(key)
		noError(t, err)
		assertEqual(t, []byte("new-value"), value)
	}

	// then only the new generation's requests are counted
	assertEqual(t, uint32(2), cache.KeyMetadata(key).RequestCount)

	// and a fresh iterator belongs to the new generation
	freshKeys := collectKeys(cache.Iterator())
	assertEqual(t, 1, len(freshKeys))
	if _, ok := freshKeys[key]; !ok {
		t.Fatalf("fresh iterator is missing new-generation key %q", key)
	}
}

// A Get that observed the pre-reset generation must not charge its hit to the
// new generation's metadata, even if Reset happens between the read and the
// hit bookkeeping.
func TestResetWatermarkRejectsStaleHit(t *testing.T) {
	t.Parallel()

	cache := newGenerationTestCache(t)
	next := 0
	key := keyForShard(cache, "key", 4, &next)
	hashedKey := cache.hash.Sum64(key)
	shard := cache.getShard(hashedKey)

	noError(t, cache.Set(key, []byte("value")))
	staleGeneration := cache.generation.Load()

	noError(t, cache.Reset())
	noError(t, cache.Set(key, []byte("new-value")))

	// the delayed hit from the previous generation is dropped
	shard.hit(hashedKey, staleGeneration)
	assertEqual(t, uint32(0), cache.KeyMetadata(key).RequestCount)

	// while a hit carrying the current generation is counted
	shard.hit(hashedKey, cache.generation.Load())
	assertEqual(t, uint32(1), cache.KeyMetadata(key).RequestCount)
}

// Repeated resets and iterating past the end must be idempotent.
func TestRepeatedResetAndIteratorEndAreIdempotent(t *testing.T) {
	t.Parallel()

	cache := newGenerationTestCache(t)
	next := 0
	key := keyForShard(cache, "key", 1, &next)

	noError(t, cache.Set(key, []byte("value")))
	iterator := cache.Iterator()
	for iterator.SetNext() {
		_, err := iterator.Value()
		noError(t, err)
	}

	// an exhausted iterator reports invalid state and stays exhausted
	for i := 0; i < 3; i++ {
		if iterator.SetNext() {
			t.Fatalf("exhausted iterator produced another entry")
		}
		_, err := iterator.Value()
		assertEqual(t, ErrInvalidIteratorState, err)
	}

	// repeated resets keep the cache empty and iterable
	for i := 0; i < 3; i++ {
		noError(t, cache.Reset())
	}
	assertEqual(t, 0, cache.Len())
	assertEqual(t, uint32(0), cache.KeyMetadata(key).RequestCount)

	empty := cache.Iterator()
	if empty.SetNext() {
		t.Fatalf("iterator over a reset cache returned an entry")
	}

	// re-inserting after repeated resets still produces a usable generation
	noError(t, cache.Set(key, []byte("new-value")))
	fresh := cache.Iterator()
	if !fresh.SetNext() {
		t.Fatalf("iterator after repeated reset is missing the new entry")
	}
	current, err := fresh.Value()
	noError(t, err)
	assertEqual(t, key, current.Key())
	assertEqual(t, []byte("new-value"), current.Value())
	if fresh.SetNext() {
		t.Fatalf("iterator returned more entries than were written")
	}
}

// A reset racing with an in-flight iterator must never expose a post-reset
// key through that iterator.
func TestIteratorConcurrentResetNeverCrossesGeneration(t *testing.T) {
	t.Parallel()

	for iteration := 0; iteration < 20; iteration++ {
		// Each round starts from a clean generation so the only keys written
		// before the reset are the ones this round tracks.
		cache := newGenerationTestCache(t)
		next := 0

		oldKeys := make([]string, 0, 4)
		for i := 0; i < 4; i++ {
			key := keyForShard(cache, "old", i*2, &next)
			oldKeys = append(oldKeys, key)
			noError(t, cache.Set(key, []byte("old-value")))
		}
		oldSet := make(map[string]struct{}, len(oldKeys))
		for _, key := range oldKeys {
			oldSet[key] = struct{}{}
		}

		iterator := cache.Iterator()
		started := make(chan struct{})
		var seen []string
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			first := true
			for iterator.SetNext() {
				if first {
					close(started)
					first = false
				}
				current, err := iterator.Value()
				if err != nil {
					continue
				}
				seen = append(seen, current.Key())
			}
			if first {
				close(started)
			}
		}()

		<-started
		noError(t, cache.Reset())
		for i := 0; i < 4; i++ {
			key := keyForShard(cache, "new", i*2+1, &next)
			noError(t, cache.Set(key, []byte("new-value")))
		}
		wg.Wait()

		for _, key := range seen {
			if _, ok := oldSet[key]; !ok {
				t.Fatalf("iterator exposed key %q that was not in the pre-reset generation", key)
			}
		}
	}
}
