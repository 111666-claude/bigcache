package bigcache

import (
	"sync"
)

type iteratorError string

func (e iteratorError) Error() string {
	return string(e)
}

// ErrInvalidIteratorState is reported when iterator is in invalid state
const ErrInvalidIteratorState = iteratorError("Iterator is in invalid state. Use SetNext() to move to next position")

// ErrCannotRetrieveEntry is reported when entry cannot be retrieved from underlying
const ErrCannotRetrieveEntry = iteratorError("Could not retrieve entry from cache")

// ErrIteratorInvalidated is reported when the cache was reset after the iterator
// was created. An invalidated iterator never returns entries from the new
// generation; it only reports that it is no longer usable.
const ErrIteratorInvalidated = iteratorError("Iterator was invalidated by a cache reset")

// errStaleGeneration is an internal sentinel used to detect that a shard lost
// the generation the iterator was created against while it was being read.
var errStaleGeneration = iteratorError("iterator generation is stale")

var emptyEntryInfo = EntryInfo{}

// EntryInfo holds informations about entry in the cache
type EntryInfo struct {
	timestamp uint64
	hash      uint64
	key       string
	value     []byte
	err       error
}

// Key returns entry's underlying key
func (e EntryInfo) Key() string {
	return e.key
}

// Hash returns entry's hash value
func (e EntryInfo) Hash() uint64 {
	return e.hash
}

// Timestamp returns entry's timestamp (time of insertion)
func (e EntryInfo) Timestamp() uint64 {
	return e.timestamp
}

// Value returns entry's underlying value
func (e EntryInfo) Value() []byte {
	return e.value
}

// EntryInfoIterator allows to iterate over entries in the cache
type EntryInfoIterator struct {
	mutex            sync.Mutex
	cache            *BigCache
	currentShard     int
	currentIndex     int
	currentEntryInfo EntryInfo
	elements         []uint64
	elementsCount    int
	valid            bool
	// generation is the reset generation the iterator was created in. Once the
	// cache (or any shard it reads from) moves past it, the iterator is stale
	// and refuses to expose entries.
	generation uint64
	stale      bool
}

// SetNext moves to next element and returns true if it exists. A false return
// after a cache Reset means the iterator was invalidated and will never yield
// entries again; Value reports ErrIteratorInvalidated in that case.
func (it *EntryInfoIterator) SetNext() bool {
	it.mutex.Lock()
	defer it.mutex.Unlock()

	if it.stale {
		return false
	}

	// Holding the reset barrier for the whole step guarantees that every entry
	// returned here belongs to the iterator's generation: Reset cannot advance
	// the generation while this call is reading shard state.
	it.cache.resetMu.RLock()
	defer it.cache.resetMu.RUnlock()

	for {
		it.valid = false

		if it.cache.generation.Load() != it.generation {
			it.invalidate()
			return false
		}

		it.currentIndex++

		if it.elementsCount > it.currentIndex {
			empty, err := it.setCurrentEntry()
			if err != nil {
				it.invalidate()
				return false
			}
			if empty {
				continue
			}
			it.valid = true
			return true
		}

		if !it.advanceShard() {
			return false
		}
	}
}

// advanceShard snapshots the next non-empty shard belonging to the iterator's
// generation. It returns false once all shards have been consumed.
func (it *EntryInfoIterator) advanceShard() bool {
	for i := it.currentShard + 1; i < it.cache.config.Shards; i++ {
		elements, count, err := it.cache.shards[i].copyHashedKeys(it.generation)
		if err != nil {
			it.invalidate()
			return false
		}

		// Non empty shard - stick with it
		if count > 0 {
			it.elements = elements
			it.elementsCount = count
			it.currentIndex = -1
			it.currentShard = i
			return true
		}
	}
	return false
}

func (it *EntryInfoIterator) invalidate() {
	it.stale = true
	it.valid = false
	it.currentEntryInfo = emptyEntryInfo
}

func (it *EntryInfoIterator) setCurrentEntry() (bool, error) {
	var entryNotFound = false
	entry, err := it.cache.shards[it.currentShard].getEntry(it.generation, it.elements[it.currentIndex])

	if err == errStaleGeneration {
		return false, err
	} else if err == ErrEntryNotFound {
		it.currentEntryInfo = emptyEntryInfo
		entryNotFound = true
	} else if err != nil {
		it.currentEntryInfo = EntryInfo{
			err: err,
		}
	} else {
		it.currentEntryInfo = EntryInfo{
			timestamp: readTimestampFromEntry(entry),
			hash:      readHashFromEntry(entry),
			key:       readKeyFromEntry(entry),
			value:     readEntry(entry),
			err:       err,
		}
	}

	return entryNotFound, nil
}

func newIterator(cache *BigCache) *EntryInfoIterator {
	// Hold the reset barrier while capturing the generation and the first
	// shard's snapshot, so a concurrent Reset cannot be observed half-applied.
	cache.resetMu.RLock()
	generation := cache.generation.Load()
	elements, count, err := cache.shards[0].copyHashedKeys(generation)
	cache.resetMu.RUnlock()

	it := &EntryInfoIterator{
		cache:         cache,
		currentShard:  0,
		currentIndex:  -1,
		elements:      elements,
		elementsCount: count,
		generation:    generation,
	}
	if err != nil {
		it.invalidate()
	}

	return it
}

// Value returns current value from the iterator. It returns
// ErrIteratorInvalidated after the cache has been reset.
func (it *EntryInfoIterator) Value() (EntryInfo, error) {
	it.mutex.Lock()
	defer it.mutex.Unlock()

	// Reset publishes the new generation before touching shards, so a single
	// atomic check is enough to stop exposing the pre-reset snapshot.
	if it.stale {
		return emptyEntryInfo, ErrIteratorInvalidated
	}
	if it.cache.generation.Load() != it.generation {
		it.invalidate()
		return emptyEntryInfo, ErrIteratorInvalidated
	}
	if !it.valid {
		return emptyEntryInfo, ErrInvalidIteratorState
	}

	return it.currentEntryInfo, it.currentEntryInfo.err
}
