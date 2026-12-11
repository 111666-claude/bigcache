package bigcache

import (
	"time"
)

// MultiGetItem is the result of one position of an ordered multi-key read.
//
// Every position of the requested key sequence produces exactly one
// MultiGetItem, including duplicate keys, missing keys and entries that are
// already past their LifeWindow. Positions are never compressed out of the
// sequence, so MultiGetItem.Index always equals the key's position in the
// original request.
//
// Value is an independent copy of the cached entry payload: it stays valid
// after later Set, Delete or eviction calls on the cache and after the cursor
// moves on to the next position. For a missing or collided key Value is nil
// and Err is ErrEntryNotFound, exactly as GetWithInfo reports.
//
// Status mirrors Response.EntryStatus of the single-key GetWithInfo call for
// the same key at the same instant: zero (no RemoveReason) for a fresh hit
// and Expired for an entry whose age reached LifeWindow. An expired entry is
// still returned with its value, matching GetWithInfo behaviour.
//
// TTL is the remaining lifetime in whole seconds at the read instant, using
// the same one-second timestamp resolution and LifeWindow boundary as the
// cache's expiry check. It is zero for missing keys and for entries that are
// already expired at the boundary.
type MultiGetItem struct {
	// Index is the position of the requested key in the original key sequence.
	Index int
	// Key is the requested key for this position.
	Key string
	// Value is a fresh, owned copy of the entry value, or nil on a miss.
	Value []byte
	// Status is the per-position expiry status, identical to GetWithInfo.
	Status RemoveReason
	// TTL is the remaining LifeWindow at read time; zero when expired or missing.
	TTL time.Duration
	// Err is nil for every entry that was found (including expired entries)
	// and ErrEntryNotFound for a missing key or a hash collision.
	Err error
}

// MultiGet reads every key in keys in request order and returns one
// MultiGetItem per position. The returned slice has the same length and order
// as keys; duplicate keys are looked up independently once per occurrence and
// missing positions are retained.
//
// Each position goes through exactly the same lookup and accounting path as
// GetWithInfo, so hit/miss statistics and per-key metadata change exactly as
// they would for a loop of single-key GetWithInfo calls. MultiGet is a
// convenience wrapper around a NewMultiGetCursor drained from position zero;
// use the cursor directly when a batch has to be cancelled and resumed.
func (c *BigCache) MultiGet(keys []string) []MultiGetItem {
	items := make([]MultiGetItem, len(keys))
	cursor := c.NewMultiGetCursor(keys)
	for {
		item, ok := cursor.Next()
		if !ok {
			break
		}
		items[item.Index] = item
	}
	return items
}

// MultiGetCursor is an ordered, resumable reader over a fixed key sequence.
//
// A cursor consumes one position per Next call. Its Position is the index of
// the next unread key, which is a stable resume token: after stopping a batch
// (for example because the caller cancelled the work after a number of
// successful items), NewMultiGetCursorFrom(keys, cursor.Position()) continues
// the same sequence at the first unread position. Already returned positions
// are never replayed and no position is skipped, including misses and expired
// entries, because every lookup advances the position by one.
//
// Each Next performs exactly one single-key read on the shard owning the key;
// the statistics effect is therefore identical to calling GetWithInfo for
// that key. Results are value copies owned by the caller.
//
// A MultiGetCursor is not safe for concurrent use by multiple goroutines. The
// underlying BigCache is safe for concurrent use and independent cursors over
// the same or different sequences may be drained concurrently.
type MultiGetCursor struct {
	cache *BigCache
	keys  []string
	pos   int
}

// NewMultiGetCursor returns a cursor over keys starting at position zero.
// It is equivalent to NewMultiGetCursorFrom(keys, 0). The key sequence is
// copied, so mutating the caller's slice after creating the cursor does not
// change the batch order or the resume positions.
func (c *BigCache) NewMultiGetCursor(keys []string) *MultiGetCursor {
	return c.NewMultiGetCursorFrom(keys, 0)
}

// NewMultiGetCursorFrom returns a cursor that resumes the sequence at
// keys[from]: the first Next call reads keys[from]. from is clamped to
// [0, len(keys)]; a negative from starts at zero and from >= len(keys)
// yields an already exhausted cursor. Passing the Position of a cursor whose
// batch was cancelled resumes the exact same sequence without repeating or
// omitting positions. The key sequence is copied.
func (c *BigCache) NewMultiGetCursorFrom(keys []string, from int) *MultiGetCursor {
	if from < 0 {
		from = 0
	}
	if from > len(keys) {
		from = len(keys)
	}
	sequence := make([]string, len(keys))
	copy(sequence, keys)
	return &MultiGetCursor{cache: c, keys: sequence, pos: from}
}

// Next reads the key at the current position, advances the position by one
// and returns the per-position result together with ok=true. A miss or an
// expired entry still consumes the position and is returned as a
// MultiGetItem carrying the corresponding status/error. Once every position
// has been consumed Next returns the zero MultiGetItem and ok=false.
func (c *MultiGetCursor) Next() (MultiGetItem, bool) {
	if c.pos >= len(c.keys) {
		return MultiGetItem{}, false
	}

	index := c.pos
	key := c.keys[index]
	item := c.cache.readMultiGetItem(key, index)
	c.pos = index + 1
	return item, true
}

// Position returns the index of the next key to be read, i.e. the number of
// positions already consumed. It is the deterministic checkpoint used by
// NewMultiGetCursorFrom to resume after a cancellation.
func (c *MultiGetCursor) Position() int {
	return c.pos
}

// Len returns the total number of positions in the key sequence, including
// positions already consumed.
func (c *MultiGetCursor) Len() int {
	return len(c.keys)
}

// readMultiGetItem resolves one sequence position through the exact same shard
// path as GetWithInfo. The insertion timestamp comes from that single lookup,
// so the TTL is derived without an additional read or stats increment.
func (c *BigCache) readMultiGetItem(key string, index int) MultiGetItem {
	hashedKey := c.hash.Sum64(key)
	shard := c.getShard(hashedKey)
	value, response, insertedAt, err := shard.getWithInfoMeta(key, hashedKey)

	item := MultiGetItem{
		Index:  index,
		Key:    key,
		Value:  value,
		Status: response.EntryStatus,
		Err:    err,
	}
	if err == nil {
		item.TTL = remainingTTL(uint64(c.clock.Epoch()), insertedAt, c.lifeWindow)
	}
	return item
}

// remainingTTL reports the whole-second lifetime left at readTime for an entry
// inserted at insertedAt with lifeWindowSeconds. The boundary rule mirrors
// cacheShard.isExpired: at readTime <= insertedAt the entry is treated as
// fresh with the full window; at age >= lifeWindow it is expired and the TTL
// is zero.
func remainingTTL(readTime, insertedAt, lifeWindowSeconds uint64) time.Duration {
	if lifeWindowSeconds == 0 {
		return 0
	}
	if readTime <= insertedAt {
		return time.Duration(lifeWindowSeconds) * time.Second
	}
	age := readTime - insertedAt
	if age >= lifeWindowSeconds {
		return 0
	}
	return time.Duration(lifeWindowSeconds-age) * time.Second
}
