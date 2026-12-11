package bigcache

import "sync/atomic"

// Snapshot is a comparable, point-in-time report of the cache usage.
//
// A Snapshot bundles the number of entries (Len), the bytes allocated by the
// entry queues (Capacity) and the aggregated statistics (Stats). All three
// parts are sampled from the same generation: for every shard the hashmap
// length, the queue capacity and the statistics are read inside a single
// read-locked critical section, instead of calling Len, Capacity and Stats in
// three separate sweeps that may observe different generations while writes,
// deletes and cleanups are in flight.
//
// Snapshot only takes the existing per-shard read locks, so single-key
// Get/Set/Delete keep their current locking granularity and are never blocked
// by a cache-wide lock.
type Snapshot struct {
	// Len is the number of live entries in the cache at the snapshot point.
	Len int

	// Capacity is the total number of bytes currently allocated by the
	// per-shard entry queues at the snapshot point. It uses the same value as
	// BigCache.Capacity.
	Capacity int

	// Stats is the aggregated cache statistics at the snapshot point.
	Stats Stats
}

// CacheSnapshot is an alias of Snapshot for callers that prefer the
// CacheSnapshot name.
type CacheSnapshot = Snapshot

// Snapshot returns a same-generation, comparable snapshot of the cache usage.
//
// The returned value is a complete report: the struct is fully assembled before
// it is handed to the caller, so concurrent readers can repeat the call and
// never observe a partially updated usage report.
func (c *BigCache) Snapshot() Snapshot {
	var snapshot Snapshot
	for _, shard := range c.shards {
		entries, capacity, stats := shard.snapshotUsage()
		snapshot.Len += entries
		snapshot.Capacity += capacity
		snapshot.Stats.Hits += stats.Hits
		snapshot.Stats.Misses += stats.Misses
		snapshot.Stats.DelHits += stats.DelHits
		snapshot.Stats.DelMisses += stats.DelMisses
		snapshot.Stats.Collisions += stats.Collisions
	}
	return snapshot
}

// CacheSnapshot is the CacheSnapshot-named equivalent of Snapshot.
func (c *BigCache) CacheSnapshot() CacheSnapshot {
	return c.Snapshot()
}

// snapshotUsage reads the entry count, allocated queue capacity and statistics
// of a single shard from one read-locked critical section. The three values
// therefore belong to the same shard generation even when concurrent
// writes, deletes and expirations are happening.
func (s *cacheShard) snapshotUsage() (entries int, capacity int, stats Stats) {
	s.lock.RLock()
	entries = len(s.hashmap)
	capacity = s.entries.Capacity()
	stats = Stats{
		Hits:       atomic.LoadInt64(&s.stats.Hits),
		Misses:     atomic.LoadInt64(&s.stats.Misses),
		DelHits:    atomic.LoadInt64(&s.stats.DelHits),
		DelMisses:  atomic.LoadInt64(&s.stats.DelMisses),
		Collisions: atomic.LoadInt64(&s.stats.Collisions),
	}
	s.lock.RUnlock()
	return entries, capacity, stats
}
