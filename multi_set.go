package bigcache

import (
	"errors"
	"sort"
)

// BatchEntry is a single key/value pair in a SetMulti batch.
type BatchEntry struct {
	// Key identifies the entry. Empty keys are rejected.
	Key string
	// Value is the payload stored under Key.
	Value []byte
}

// multiSetTestHooks holds optional synchronisation points used only by tests
// to prove transaction atomicity. It is never set by production code.
type multiSetTestHooks struct {
	// beforeTxLock, when non-nil, is invoked before SetMulti takes the
	// transaction write lock. A test can block on a channel inside it to park
	// the batch while concurrent readers verify the pre-batch generation.
	beforeTxLock func()
}

// SetMultiTestHooks installs (or clears, with nil) test-only synchronisation
// hooks on the cache. It is intended exclusively for use inside this module's
// tests.
func (c *BigCache) SetMultiTestHooks(hooks *multiSetTestHooks) {
	c.testHooks = hooks
}

// shardBatch holds the entries of one batch that belong to a single shard,
// together with the rollback record captured before touching the shard.
type shardBatch struct {
	entries []BatchEntry
	changes []multiSetChange
}

// SetMulti saves multiple entries with a single commit boundary: either every
// entry becomes visible at once, or none of them do. Reads issued while the
// batch is in progress observe either the previous generation of the affected
// keys or the new one, never a partially applied batch.
//
// A key appearing more than once follows last-write-wins semantics within the
// batch. On failure every overwritten key is restored to its pre-call value,
// insertion timestamp (and therefore TTL) and hashmap position, so retrying the
// corrected batch is safe. No eviction happens while a batch is applied: if the
// entries do not fit without evicting, the whole batch is rejected.
func (c *BigCache) SetMulti(entries []BatchEntry) error {
	if len(entries) == 0 {
		return nil
	}

	// Validate before any state changes.
	for _, entry := range entries {
		if entry.Key == "" {
			return ErrEmptyKey
		}
	}

	// Resolve in-batch duplicate keys up front. A map keeps the last value for
	// each key, which is the last-write-wins rule, and leaves every shard
	// transaction with unique keys.
	unique := make(map[string]BatchEntry, len(entries))
	order := make([]string, 0, len(entries))
	for _, entry := range entries {
		if _, seen := unique[entry.Key]; !seen {
			order = append(order, entry.Key)
		}
		unique[entry.Key] = entry
	}

	timestamp := uint64(c.clock.Epoch())

	// Group the unique entries by shard.
	groups := make(map[int]*shardBatch)
	for _, key := range order {
		entry := unique[key]
		hashedKey := c.hash.Sum64(entry.Key)
		shardID := int(hashedKey & c.shardMask)
		group := groups[shardID]
		if group == nil {
			group = &shardBatch{}
			groups[shardID] = group
		}
		group.entries = append(group.entries, entry)
	}

	// Lock the involved shards in ascending order so concurrent batches can
	// never deadlock against each other. The global write lock excludes every
	// ordinary read and single-key write until commit or rollback completes,
	// which is what makes the batch a single visible generation.
	shardIDs := make([]int, 0, len(groups))
	for shardID := range groups {
		shardIDs = append(shardIDs, shardID)
	}
	sort.Ints(shardIDs)

	if c.testHooks != nil && c.testHooks.beforeTxLock != nil {
		c.testHooks.beforeTxLock()
	}

	c.txLock.Lock()
	defer c.txLock.Unlock()

	locked := make([]*cacheShard, 0, len(shardIDs))
	for _, shardID := range shardIDs {
		s := c.shards[shardID]
		s.lock.Lock()
		locked = append(locked, s)
	}

	commitErr := c.applyBatches(shardIDs, groups, timestamp)
	if commitErr != nil {
		// Restore the pre-transaction state before any lock is released.
		for i := len(shardIDs) - 1; i >= 0; i-- {
			group := groups[shardIDs[i]]
			if group.changes != nil {
				c.shards[shardIDs[i]].rollbackMultiSet(group.changes)
			}
		}
	}

	for i := len(locked) - 1; i >= 0; i-- {
		locked[i].lock.Unlock()
	}

	return commitErr
}

// applyBatches first snapshots and capacity-checks every involved shard, and
// only publishes once all checks have passed. The caller holds the locks of
// every shard listed in shardIDs.
func (c *BigCache) applyBatches(shardIDs []int, groups map[int]*shardBatch, timestamp uint64) error {
	// Phase 1: snapshot old indices and prove every entry fits without eviction.
	for _, shardID := range shardIDs {
		s := c.shards[shardID]
		group := groups[shardID]

		hashedKeys := make([]uint64, len(group.entries))
		neededSizes := make([]int, len(group.entries))
		for i, entry := range group.entries {
			hashedKey := c.hash.Sum64(entry.Key)
			hashedKeys[i] = hashedKey
			w := wrapEntry(timestamp, hashedKey, entry.Key, entry.Value, &s.entryBuffer)
			neededSizes[i] = len(w)
		}

		group.changes = s.beginMultiSet(hashedKeys)
		if !s.canFitMultiSet(neededSizes) {
			return errors.New("entry is bigger than max shard size")
		}
	}

	// Phase 2: all checks passed, publish the whole batch. A Push cannot fail
	// here because the phase-1 check guaranteed room without eviction; the error
	// handling stays as a defensive guard that triggers a full rollback.
	for _, shardID := range shardIDs {
		s := c.shards[shardID]
		group := groups[shardID]

		hashedKeys := make([]uint64, len(group.entries))
		keys := make([]string, len(group.entries))
		values := make([][]byte, len(group.entries))
		for i, entry := range group.entries {
			hashedKeys[i] = c.hash.Sum64(entry.Key)
			keys[i] = entry.Key
			values[i] = entry.Value
		}
		if err := s.applyMultiSet(timestamp, keys, hashedKeys, values); err != nil {
			return err
		}
	}
	return nil
}
