package bigcache

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"time"
)

const (
	minimumEntriesInShard = 10 // Minimum number of entries in single shard
)

// BigCache is fast, concurrent, evicting cache created to keep big number of entries without impact on performance.
// It keeps entries on heap but omits GC for them. To achieve that, operations take place on byte arrays,
// therefore entries (de)serialization in front of the cache will be needed in most use cases.
type BigCache struct {
	shards     []*cacheShard
	lifeWindow uint64
	clock      clock
	hash       Hasher
	config     Config
	shardMask  uint64
	close      chan struct{}
	closeOnce  sync.Once

	// Lifecycle barrier. Every public operation is admitted by begin(), which
	// either registers it as in-flight or rejects it once the cache is closed.
	// Close flips the state and then waits for the in-flight count to drain, so
	// when Close returns no earlier operation is still running and every later
	// one observes the terminal state. The fast path uses atomics only; the
	// mutex/cond are touched solely by Close and by the last draining operation.
	lifeMu   sync.Mutex
	lifeCond *sync.Cond
	inflight atomic.Int64
	closed   atomic.Bool
}

// Response will contain metadata about the entry for which GetWithInfo(key) was called
type Response struct {
	EntryStatus RemoveReason
}

// RemoveReason is a value used to signal to the user why a particular key was removed in the OnRemove callback.
type RemoveReason uint32

const (
	_ RemoveReason = iota
	// Expired means the key is past its LifeWindow.
	Expired
	// NoSpace means the key is the oldest and the cache size was at its maximum when Set was called, or the
	// entry exceeded the maximum shard size.
	NoSpace
	// Deleted means Delete was called and this key was removed as a result.
	Deleted
)

// New initialize new instance of BigCache
func New(ctx context.Context, config Config) (*BigCache, error) {
	return newBigCache(ctx, config, &systemClock{})
}

// NewBigCache initialize new instance of BigCache
//
// Deprecated: NewBigCache is deprecated, please use New(ctx, config) instead,
// New takes in context and can gracefully
// shutdown with context cancellations
func NewBigCache(config Config) (*BigCache, error) {
	return newBigCache(context.Background(), config, &systemClock{})
}

func newBigCache(ctx context.Context, config Config, clock clock) (*BigCache, error) {
	if !isPowerOfTwo(config.Shards) {
		return nil, errors.New("Shards number must be power of two") //nolint:staticcheck // keep for backward compatibility
	}
	if config.MaxEntrySize < 0 {
		return nil, errors.New("MaxEntrySize must be >= 0")
	}
	if config.MaxEntriesInWindow < 0 {
		return nil, errors.New("MaxEntriesInWindow must be >= 0")
	}
	if config.HardMaxCacheSize < 0 {
		return nil, errors.New("HardMaxCacheSize must be >= 0")
	}

	lifeWindowSeconds := uint64(config.LifeWindow.Seconds())
	if config.CleanWindow > 0 && lifeWindowSeconds == 0 {
		return nil, errors.New("LifeWindow must be >= 1s when CleanWindow is set")
	}

	if config.Hasher == nil {
		config.Hasher = newDefaultHasher()
	}

	cache := &BigCache{
		shards:     make([]*cacheShard, config.Shards),
		lifeWindow: lifeWindowSeconds,
		clock:      clock,
		hash:       config.Hasher,
		config:     config,
		shardMask:  uint64(config.Shards - 1),
		close:      make(chan struct{}),
	}
	cache.lifeCond = sync.NewCond(&cache.lifeMu)

	var onRemove func(wrappedEntry []byte, reason RemoveReason)
	if config.OnRemoveWithMetadata != nil {
		onRemove = cache.providedOnRemoveWithMetadata
	} else if config.OnRemove != nil {
		onRemove = cache.providedOnRemove
	} else if config.OnRemoveWithReason != nil {
		onRemove = cache.providedOnRemoveWithReason
	} else {
		onRemove = cache.notProvidedOnRemove
	}

	for i := 0; i < config.Shards; i++ {
		cache.shards[i] = initNewShard(config, onRemove, clock)
	}

	if config.CleanWindow > 0 {
		go func() {
			ticker := time.NewTicker(config.CleanWindow)
			defer ticker.Stop()
			for {
				select {
				case <-ctx.Done():
					return
				case t := <-ticker.C:
					cache.cleanUp(uint64(t.Unix()))
				case <-cache.close:
					return
				}
			}
		}()
	}

	// A cancelled context is a shutdown signal: it must transition the cache
	// into the same terminal closed state as Close, not merely stop the
	// cleaning goroutine while leaving the cache readable and writable. If the
	// context is already cancelled, close synchronously so the returned cache
	// is deterministically closed.
	if ctx.Done() != nil {
		if ctx.Err() != nil {
			_ = cache.Close()
		} else {
			go func() {
				select {
				case <-ctx.Done():
					_ = cache.Close()
				case <-cache.close:
				}
			}()
		}
	}

	return cache, nil
}

// begin marks the start of an operation. It reports false when the cache has
// already been closed, in which case the caller must not touch any shard.
//
// The fast path rejects calls to an already closed cache without touching the
// counter, so a stream of rejected calls cannot keep Close waiting. The
// increment is followed by a second check: if that check sees the closed state
// set by a concurrent Close, the operation backs out; if it does not, then
// Close's counter read is ordered after the increment and will wait for it.
func (c *BigCache) begin() bool {
	if c.closed.Load() {
		return false
	}
	c.inflight.Add(1)
	if c.closed.Load() {
		c.end()
		return false
	}
	return true
}

// end marks the end of an operation that was admitted by begin.
func (c *BigCache) end() {
	if c.inflight.Add(-1) != 0 {
		return
	}
	// Only a close that already published the state can be waiting, so an open
	// cache keeps this entirely off the hot path. If closed is not yet visible
	// here, then Close's subsequent counter read is guaranteed to observe the
	// zero we just stored and it will not wait.
	if c.closed.Load() {
		c.lifeMu.Lock()
		c.lifeCond.Broadcast()
		c.lifeMu.Unlock()
	}
}

// IsClosed reports whether the cache has reached its terminal closed state.
// It is safe to call concurrently with Close and with any other entry point.
func (c *BigCache) IsClosed() bool {
	return c.closed.Load()
}

// Close is used to signal a shutdown of the cache when you are done with it.
// This allows the cleaning goroutines to exit and ensures references are not
// kept to the cache preventing GC of the entire cache.
//
// Close is terminal: once it returns, no operation is still running, and every
// subsequent call to an entry point reports ErrCacheClosed (value-only entry
// points such as Len return their zero value). Iterators created before Close
// stop yielding entries. Close is idempotent and safe to call concurrently.
//
// Close waits for operations that are already in flight, so it must not be
// called from inside a callback the cache invokes (OnRemove, OnRemoveWithReason,
// OnRemoveWithMetadata): such a callback runs within an in-flight operation and
// calling Close from it would wait on itself.
func (c *BigCache) Close() error {
	c.closeOnce.Do(func() {
		c.lifeMu.Lock()
		c.closed.Store(true)
		// Wake the cleaning goroutine immediately. New operations are rejected
		// from this point on; operations admitted earlier are still counted.
		close(c.close)
		c.lifeMu.Unlock()
	})

	// Every caller, not just the one that flipped the state, waits for the
	// admitted operations to drain. Otherwise a concurrent second Close could
	// return while the first is still waiting, and its caller would see
	// "closed" while the cache is still changing.
	c.lifeMu.Lock()
	for c.inflight.Load() > 0 {
		// Wait re-acquires lifeMu before returning, so an in-flight operation
		// that observes the closed flag will serialize against this lock and
		// then broadcast.
		c.lifeCond.Wait()
	}
	c.lifeMu.Unlock()
	return nil
}

// Get reads entry for the key.
// It returns an ErrEntryNotFound when
// no entry exists for the given key.
// After Close it returns ErrCacheClosed.
func (c *BigCache) Get(key string) ([]byte, error) {
	if !c.begin() {
		return nil, ErrCacheClosed
	}
	defer c.end()

	hashedKey := c.hash.Sum64(key)
	shard := c.getShard(hashedKey)
	return shard.get(key, hashedKey)
}

// GetWithInfo reads entry for the key with Response info.
// It returns an ErrEntryNotFound when
// no entry exists for the given key.
// After Close it returns ErrCacheClosed.
func (c *BigCache) GetWithInfo(key string) ([]byte, Response, error) {
	if !c.begin() {
		return nil, Response{}, ErrCacheClosed
	}
	defer c.end()

	hashedKey := c.hash.Sum64(key)
	shard := c.getShard(hashedKey)
	return shard.getWithInfo(key, hashedKey)
}

// Set saves entry under the key.
// After Close it returns ErrCacheClosed and does not modify the cache.
func (c *BigCache) Set(key string, entry []byte) error {
	if !c.begin() {
		return ErrCacheClosed
	}
	defer c.end()

	hashedKey := c.hash.Sum64(key)
	shard := c.getShard(hashedKey)
	return shard.set(key, hashedKey, entry)
}

// Append appends entry under the key if key exists, otherwise
// it will set the key (same behaviour as Set()). With Append() you can
// concatenate multiple entries under the same key in a lock-optimized way.
// After Close it returns ErrCacheClosed and does not modify the cache.
func (c *BigCache) Append(key string, entry []byte) error {
	if !c.begin() {
		return ErrCacheClosed
	}
	defer c.end()

	hashedKey := c.hash.Sum64(key)
	shard := c.getShard(hashedKey)
	return shard.append(key, hashedKey, entry)
}

// Delete removes the key.
// After Close it returns ErrCacheClosed and does not modify the cache.
func (c *BigCache) Delete(key string) error {
	if !c.begin() {
		return ErrCacheClosed
	}
	defer c.end()

	hashedKey := c.hash.Sum64(key)
	shard := c.getShard(hashedKey)
	return shard.del(hashedKey)
}

// Reset empties all cache shards.
// After Close it returns ErrCacheClosed and does not modify the cache.
func (c *BigCache) Reset() error {
	if !c.begin() {
		return ErrCacheClosed
	}
	defer c.end()

	for _, shard := range c.shards {
		shard.reset(c.config)
	}
	return nil
}

// ResetStats resets cache stats.
// After Close it returns ErrCacheClosed and does not modify the cache.
func (c *BigCache) ResetStats() error {
	if !c.begin() {
		return ErrCacheClosed
	}
	defer c.end()

	for _, shard := range c.shards {
		shard.resetStats()
	}
	return nil
}

// Len computes the number of entries in the cache.
// After Close it returns 0.
func (c *BigCache) Len() int {
	if !c.begin() {
		return 0
	}
	defer c.end()

	var len int
	for _, shard := range c.shards {
		len += shard.len()
	}
	return len
}

// Capacity returns the amount of bytes stored in the cache.
// After Close it returns 0.
func (c *BigCache) Capacity() int {
	if !c.begin() {
		return 0
	}
	defer c.end()

	var len int
	for _, shard := range c.shards {
		len += shard.capacity()
	}
	return len
}

// Stats returns cache's statistics.
// After Close it returns the zero Stats.
func (c *BigCache) Stats() Stats {
	if !c.begin() {
		return Stats{}
	}
	defer c.end()

	var s Stats
	for _, shard := range c.shards {
		tmp := shard.getStats()
		s.Hits += tmp.Hits
		s.Misses += tmp.Misses
		s.DelHits += tmp.DelHits
		s.DelMisses += tmp.DelMisses
		s.Collisions += tmp.Collisions
	}
	return s
}

// KeyMetadata returns number of times a cached resource was requested.
// After Close it returns the zero Metadata.
func (c *BigCache) KeyMetadata(key string) Metadata {
	if !c.begin() {
		return Metadata{}
	}
	defer c.end()

	hashedKey := c.hash.Sum64(key)
	shard := c.getShard(hashedKey)
	return shard.getKeyMetadataWithLock(hashedKey)
}

// Iterator returns iterator function to iterate over EntryInfo's from whole cache.
// An iterator obtained before Close stops yielding entries once Close returns;
// an iterator obtained after Close yields no entries.
func (c *BigCache) Iterator() *EntryInfoIterator {
	return newIterator(c)
}

func (c *BigCache) onEvict(oldestEntry []byte, currentTimestamp uint64, evict func(reason RemoveReason) error) bool {
	oldestTimestamp := readTimestampFromEntry(oldestEntry)
	if currentTimestamp < oldestTimestamp {
		return false
	}
	if currentTimestamp-oldestTimestamp > c.lifeWindow {
		evict(Expired)
		return true
	}
	return false
}

func (c *BigCache) cleanUp(currentTimestamp uint64) {
	if !c.begin() {
		return
	}
	defer c.end()

	for _, shard := range c.shards {
		shard.cleanUp(currentTimestamp)
	}
}

func (c *BigCache) getShard(hashedKey uint64) (shard *cacheShard) {
	return c.shards[hashedKey&c.shardMask]
}

func (c *BigCache) providedOnRemove(wrappedEntry []byte, reason RemoveReason) {
	c.config.OnRemove(readKeyFromEntry(wrappedEntry), readEntry(wrappedEntry))
}

func (c *BigCache) providedOnRemoveWithReason(wrappedEntry []byte, reason RemoveReason) {
	if c.config.onRemoveFilter == 0 || (1<<uint(reason))&c.config.onRemoveFilter > 0 {
		c.config.OnRemoveWithReason(readKeyFromEntry(wrappedEntry), readEntry(wrappedEntry), reason)
	}
}

func (c *BigCache) notProvidedOnRemove(wrappedEntry []byte, reason RemoveReason) {
}

func (c *BigCache) providedOnRemoveWithMetadata(wrappedEntry []byte, reason RemoveReason) {
	key := readKeyFromEntry(wrappedEntry)

	hashedKey := c.hash.Sum64(key)
	shard := c.getShard(hashedKey)
	c.config.OnRemoveWithMetadata(key, readEntry(wrappedEntry), shard.getKeyMetadata(hashedKey))
}
