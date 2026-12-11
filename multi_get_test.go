package bigcache

import (
	"bytes"
	"context"
	"fmt"
	"sync"
	"testing"
	"time"
)

// This file is the acceptance suite for the ordered, resumable multi-key
// read entry (MultiGet / MultiGetCursor). The fixed key sequence and the
// independent key table below are the single source of expected per-position
// state; every expectation is derived from the table and the frozen clock,
// never from the batch implementation under test.

const multiGetLifeWindow = 10 * time.Second

// multiGetReadAt is the frozen read instant. Entries are inserted on the same
// whole-second clock at the timestamps recorded in multiGetKeyTable.
const multiGetReadAt int64 = 10

// multiGetSeq is the fixed key sequence exercised by every lifecycle check.
// It covers, in order:
//   - positions 0 and 1: the same key "dup" read twice (duplicate hits, and
//     the two successful items after which the lifecycle test cancels);
//   - position 2: a missing key;
//   - position 3: "expired" inserted at t=0 with a 10s window, so at t=10 it
//     sits exactly on the expiry boundary ("just expired");
//   - positions 4, 6, 7: fresh keys with three different remaining TTLs;
//   - position 5: another missing key;
//   - position 8: the duplicate key again later in the sequence;
//   - position 9: the first missing key repeated (duplicate miss).
var multiGetSeq = []string{
	"dup", "dup", "missing-a", "expired", "ttl8",
	"missing-b", "ttl5", "ttl9", "dup", "missing-a",
}

// multiGetKeyTable is the independent oracle: setup time, stored value and the
// exact TTL/status expected at multiGetReadAt under a 10s LifeWindow.
var multiGetKeyTable = map[string]struct {
	value      string
	insertedAt int64
	wantTTL    time.Duration
	expired    bool
}{
	"dup":     {value: "DUP-VALUE", insertedAt: 9, wantTTL: 9 * time.Second},
	"ttl9":    {value: "TTL9-VALUE", insertedAt: 9, wantTTL: 9 * time.Second},
	"ttl8":    {value: "TTL8-VALUE", insertedAt: 8, wantTTL: 8 * time.Second},
	"ttl5":    {value: "TTL5-VALUE", insertedAt: 5, wantTTL: 5 * time.Second},
	"expired": {value: "EXP-VALUE", insertedAt: 0, wantTTL: 0, expired: true},
}

type multiGetFixture struct {
	cache *BigCache
	clock *mockedClock
}

// newMultiGetFixture builds a single-shard StatsEnabled cache on a frozen
// clock, populates the independent key table on the timeline above and parks
// the clock at the fixed read instant.
func newMultiGetFixture(t *testing.T) *multiGetFixture {
	t.Helper()

	clock := &mockedClock{value: 0}
	cache, err := newBigCache(context.Background(), Config{
		Shards:             1,
		LifeWindow:         multiGetLifeWindow,
		MaxEntriesInWindow: 100,
		MaxEntrySize:       256,
		StatsEnabled:       true,
	}, clock)
	if err != nil {
		t.Fatalf("newBigCache: %v", err)
	}
	t.Cleanup(func() { _ = cache.Close() })

	setAt := func(at int64, key, value string) {
		clock.set(at)
		if err := cache.Set(key, []byte(value)); err != nil {
			t.Fatalf("Set(%q) at t=%d: %v", key, at, err)
		}
	}
	setAt(0, "expired", "EXP-VALUE")
	setAt(5, "ttl5", "TTL5-VALUE")
	setAt(8, "ttl8", "TTL8-VALUE")
	setAt(9, "dup", "DUP-VALUE")
	setAt(9, "ttl9", "TTL9-VALUE")
	clock.set(multiGetReadAt)

	return &multiGetFixture{cache: cache, clock: clock}
}

// checkMultiGetItem asserts one position against the independent key table.
func checkMultiGetItem(t *testing.T, position int, item MultiGetItem) {
	t.Helper()

	key := multiGetSeq[position]
	if item.Index != position {
		t.Errorf("position %d (%q): item.Index=%d, want %d", position, key, item.Index, position)
	}
	if item.Key != key {
		t.Errorf("position %d: item.Key=%q, want %q", position, item.Key, key)
	}

	want, known := multiGetKeyTable[key]
	if !known {
		if item.Err != ErrEntryNotFound {
			t.Errorf("position %d (%q): err=%v, want ErrEntryNotFound", position, key, item.Err)
		}
		if item.Value != nil {
			t.Errorf("position %d (%q): value=%q, want nil for a missing key", position, key, item.Value)
		}
		if item.Status != 0 {
			t.Errorf("position %d (%q): Status=%v, want 0", position, key, item.Status)
		}
		if item.TTL != 0 {
			t.Errorf("position %d (%q): TTL=%s, want 0", position, key, item.TTL)
		}
		return
	}

	if item.Err != nil {
		t.Errorf("position %d (%q): unexpected err=%v", position, key, item.Err)
	}
	if wantValue := []byte(want.value); !bytes.Equal(item.Value, wantValue) {
		t.Errorf("position %d (%q): value=%q, want %q", position, key, item.Value, want.value)
	}
	wantStatus := RemoveReason(0)
	if want.expired {
		wantStatus = Expired
	}
	if item.Status != wantStatus {
		t.Errorf("position %d (%q): Status=%v, want %v", position, key, item.Status, wantStatus)
	}
	if item.TTL != want.wantTTL {
		t.Errorf("position %d (%q): TTL=%s, want %s", position, key, item.TTL, want.wantTTL)
	}
}

func drainMultiGetCursor(cursor *MultiGetCursor) []MultiGetItem {
	var items []MultiGetItem
	for {
		item, ok := cursor.Next()
		if !ok {
			return items
		}
		items = append(items, item)
	}
}

func isZeroMultiGetItem(item MultiGetItem) bool {
	return item.Index == 0 && item.Key == "" && item.Value == nil &&
		item.Status == 0 && item.TTL == 0 && item.Err == nil
}

func statsDelta(before, after Stats) Stats {
	return Stats{
		Hits:       after.Hits - before.Hits,
		Misses:     after.Misses - before.Misses,
		DelHits:    after.DelHits - before.DelHits,
		DelMisses:  after.DelMisses - before.DelMisses,
		Collisions: after.Collisions - before.Collisions,
	}
}

// TestMultiGetCursor is the headline acceptance gate for the ordered
// resumable multi-key read. It runs the fixed sequence through the public
// entries and checks both acceptance gates:
//  1. per-position value/status/TTL agree with the independent table and with
//     a plain loop of single-key GetWithInfo on an identical cache;
//  2. cancelling after the second successful item and resuming from the
//     deterministic Position checkpoint yields every position exactly once,
//     keeps stats equal to the pure per-key reference, and keeps returned
//     snapshots stable under later writes.
func TestMultiGetCursor(t *testing.T) {
	t.Run("ordered_results_match_single_key_reads", func(t *testing.T) {
		// Independent reference: the same fixed sequence read entirely
		// through the single-key GetWithInfo entry on an identical cache.
		ref := newMultiGetFixture(t)
		refBefore := ref.cache.Stats()
		var refValues [][]byte
		var refResponses []Response
		var refErrs []error
		for _, key := range multiGetSeq {
			value, response, err := ref.cache.GetWithInfo(key)
			refValues = append(refValues, value)
			refResponses = append(refResponses, response)
			refErrs = append(refErrs, err)
		}
		refDelta := statsDelta(refBefore, ref.cache.Stats())

		// One-shot batch entry must preserve order and every position.
		batch := newMultiGetFixture(t)
		if got := batch.cache.Len(); got != len(multiGetKeyTable) {
			t.Fatalf("setup Len()=%d, want %d", got, len(multiGetKeyTable))
		}
		batchBefore := batch.cache.Stats()
		items := batch.cache.MultiGet(multiGetSeq)
		batchDelta := statsDelta(batchBefore, batch.cache.Stats())

		if len(items) != len(multiGetSeq) {
			t.Fatalf("MultiGet returned %d items, want %d (missing positions must not be compressed)",
				len(items), len(multiGetSeq))
		}
		for i := range multiGetSeq {
			checkMultiGetItem(t, i, items[i])
			if !bytes.Equal(items[i].Value, refValues[i]) {
				t.Errorf("position %d (%q): batch value=%q, single-key Get=%q",
					i, multiGetSeq[i], items[i].Value, refValues[i])
			}
			if items[i].Status != refResponses[i].EntryStatus {
				t.Errorf("position %d (%q): batch Status=%v, GetWithInfo Status=%v",
					i, multiGetSeq[i], items[i].Status, refResponses[i].EntryStatus)
			}
			if items[i].Err != refErrs[i] {
				t.Errorf("position %d (%q): batch err=%v, GetWithInfo err=%v",
					i, multiGetSeq[i], items[i].Err, refErrs[i])
			}
		}

		// The batch entry must accumulate exactly the same read stats as the
		// same sequence of single-key reads: 7 found positions (the boundary
		// expired entry still counts as a hit, as GetWithInfo does) and 3 misses.
		if batchDelta != refDelta {
			t.Errorf("batch stats delta=%+v, single-key reference delta=%+v", batchDelta, refDelta)
		}
		if batchDelta.Hits != 7 || batchDelta.Misses != 3 || batchDelta.Collisions != 0 {
			t.Errorf("unexpected batch read accounting: %+v (want Hits=7 Misses=3 Collisions=0)", batchDelta)
		}

		// Per-key metadata must count each sequence occurrence exactly once
		// and agree with the single-key reference (no double accumulation).
		for key, wantCount := range map[string]uint32{
			"dup": 3, "expired": 1, "ttl8": 1, "ttl5": 1, "ttl9": 1,
			"missing-a": 0, "missing-b": 0,
		} {
			if got := batch.cache.KeyMetadata(key).RequestCount; got != wantCount {
				t.Errorf("KeyMetadata(%q)=%d, want %d", key, got, wantCount)
			}
			if got := batch.cache.KeyMetadata(key).RequestCount; got != ref.cache.KeyMetadata(key).RequestCount {
				t.Errorf("KeyMetadata(%q) diverges from single-key reference: batch=%d ref=%d",
					key, got, ref.cache.KeyMetadata(key).RequestCount)
			}
		}

		// Reads never insert or remove entries.
		if got := batch.cache.Len(); got != len(multiGetKeyTable) {
			t.Errorf("Len() changed by batch read: %d, want %d", got, len(multiGetKeyTable))
		}

		// The cursor drain path used for cancellation/resume must produce the
		// same ordered result as the one-shot entry.
		cursorCache := newMultiGetFixture(t)
		cursorItems := drainMultiGetCursor(cursorCache.cache.NewMultiGetCursor(multiGetSeq))
		if len(cursorItems) != len(multiGetSeq) {
			t.Fatalf("cursor drain produced %d items, want %d", len(cursorItems), len(multiGetSeq))
		}
		for i := range multiGetSeq {
			checkMultiGetItem(t, i, cursorItems[i])
		}
	})

	t.Run("cancel_after_second_success_then_resume", func(t *testing.T) {
		cacheFixture := newMultiGetFixture(t)
		cache := cacheFixture.cache
		beforeStats := cache.Stats()

		cursor := cache.NewMultiGetCursor(multiGetSeq)
		if cursor.Len() != len(multiGetSeq) || cursor.Position() != 0 {
			t.Fatalf("new cursor Len=%d Position=%d, want %d, 0",
				cursor.Len(), cursor.Position(), len(multiGetSeq))
		}

		// Phase A: stop immediately after the second successful item. The
		// sequence opens with two independent "dup" hits, so the checkpoint
		// is the deterministic index 2.
		var phaseA []MultiGetItem
		successful := 0
		for successful < 2 {
			item, ok := cursor.Next()
			if !ok {
				t.Fatalf("cursor exhausted after %d successful items; phase A has %d items",
					successful, len(phaseA))
			}
			phaseA = append(phaseA, item)
			if item.Err == nil {
				successful++
			}
		}
		resumeFrom := cursor.Position()
		if resumeFrom != 2 {
			t.Fatalf("checkpoint Position()=%d, want 2 (after the second successful item)", resumeFrom)
		}
		if len(phaseA) != 2 || phaseA[0].Index != 0 || phaseA[1].Index != 1 {
			t.Fatalf("phase A must contain positions 0 and 1, got %+v", phaseA)
		}
		for _, item := range phaseA {
			checkMultiGetItem(t, item.Index, item)
		}

		// Stats at the cancellation checkpoint reflect exactly the consumed
		// positions: two duplicate hits, nothing else.
		midDelta := statsDelta(beforeStats, cache.Stats())
		if midDelta.Hits != 2 || midDelta.Misses != 0 {
			t.Errorf("stats at cancel checkpoint: %+v, want Hits=2 Misses=0", midDelta)
		}
		if got := cache.KeyMetadata("dup").RequestCount; got != 2 {
			t.Errorf("dup metadata at checkpoint=%d, want 2", got)
		}

		// Snapshot the returned values with the test's own copies before the
		// later writes.
		snapshotsA := make([][]byte, len(phaseA))
		for i, item := range phaseA {
			snapshotsA[i] = append([]byte(nil), item.Value...)
		}

		// Cancellation point: the original cursor is abandoned; only the
		// Position checkpoint is needed to continue. Now perform subsequent
		// writes, including overwriting the key already returned. BigCache's
		// lazy expiry on Set may evict the boundary-expired head; the mirrored
		// reference below replays the identical write schedule so the resumed
		// tail is compared against per-key reads under the same state.
		if err := cache.Set("dup", []byte("DUP-VALUE-REWRITTEN")); err != nil {
			t.Fatalf("Set(dup rewrite): %v", err)
		}
		if err := cache.Set("write-after-cancel", []byte("LATE")); err != nil {
			t.Fatalf("Set(write-after-cancel): %v", err)
		}

		// Resume from the deterministic checkpoint.
		resumed := cache.NewMultiGetCursorFrom(multiGetSeq, resumeFrom)
		if resumed.Position() != resumeFrom {
			t.Fatalf("resumed cursor Position=%d, want %d", resumed.Position(), resumeFrom)
		}
		phaseB := drainMultiGetCursor(resumed)
		if want := len(multiGetSeq) - resumeFrom; len(phaseB) != want {
			t.Fatalf("resumed tail produced %d items, want %d (missing positions must not disappear)",
				len(phaseB), want)
		}

		// Assemble the full sequence by original index and prove every
		// position appears exactly once: no replay of completed items and no
		// omission of any tail position.
		all := make([]MultiGetItem, len(multiGetSeq))
		seen := make([]bool, len(multiGetSeq))
		consume := func(item MultiGetItem) {
			if item.Index < 0 || item.Index >= len(multiGetSeq) {
				t.Errorf("item has out-of-range Index=%d (key=%q)", item.Index, item.Key)
				return
			}
			if seen[item.Index] {
				t.Errorf("position %d (%q) was replayed", item.Index, multiGetSeq[item.Index])
			}
			seen[item.Index] = true
			all[item.Index] = item
		}
		for _, item := range phaseA {
			consume(item)
		}
		for _, item := range phaseB {
			consume(item)
		}
		for i, ok := range seen {
			if !ok {
				t.Errorf("position %d (%q) is missing from the cancelled+resumed batch", i, multiGetSeq[i])
			}
		}

		// The two snapshots returned before the writes must be untouched:
		// later writes cannot rewrite already returned values.
		for i, item := range phaseA {
			if !bytes.Equal(item.Value, []byte("DUP-VALUE")) {
				t.Errorf("returned snapshot %d was rewritten: value=%q, want DUP-VALUE", i, item.Value)
			}
			if !bytes.Equal(item.Value, snapshotsA[i]) {
				t.Errorf("test snapshot %d diverged from returned item", i)
			}
		}
		// The resumed read of the duplicated key at position 8 observes the
		// new value (resume reads current state), while the earlier snapshots
		// keep the old one.
		if got := all[8].Value; !bytes.Equal(got, []byte("DUP-VALUE-REWRITTEN")) {
			t.Errorf("resumed position 8 (dup) value=%q, want rewritten DUP-VALUE-REWRITTEN", got)
		}

		// Mirror the exact phase/read/write schedule with plain single-key
		// GetWithInfo on an identical fixture, then compare stats and every
		// post-cancel position against it.
		ref := newMultiGetFixture(t)
		refBefore := ref.cache.Stats()
		for i := 0; i < 2; i++ {
			if _, _, err := ref.cache.GetWithInfo(multiGetSeq[i]); err != nil {
				t.Fatalf("reference phase A Get(%q): %v", multiGetSeq[i], err)
			}
		}
		if err := ref.cache.Set("dup", []byte("DUP-VALUE-REWRITTEN")); err != nil {
			t.Fatalf("reference Set(dup rewrite): %v", err)
		}
		if err := ref.cache.Set("write-after-cancel", []byte("LATE")); err != nil {
			t.Fatalf("reference Set(write-after-cancel): %v", err)
		}
		var refTail []MultiGetItem
		for i := resumeFrom; i < len(multiGetSeq); i++ {
			value, response, err := ref.cache.GetWithInfo(multiGetSeq[i])
			refTail = append(refTail, MultiGetItem{
				Index: i, Key: multiGetSeq[i], Value: value, Status: response.EntryStatus, Err: err,
			})
		}
		refDelta := statsDelta(refBefore, ref.cache.Stats())
		cacheDelta := statsDelta(beforeStats, cache.Stats())
		if cacheDelta != refDelta {
			t.Errorf("cancelled+resumed stats delta=%+v, mirrored single-key delta=%+v", cacheDelta, refDelta)
		}
		if cacheDelta.Hits+cacheDelta.Misses != int64(len(multiGetSeq)) {
			t.Errorf("total read accounting=%d for %d positions; every position must be read exactly once",
				cacheDelta.Hits+cacheDelta.Misses, len(multiGetSeq))
		}
		for j, item := range phaseB {
			refItem := refTail[j]
			if !bytes.Equal(item.Value, refItem.Value) || item.Status != refItem.Status || item.Err != refItem.Err {
				t.Errorf("resumed position %d (%q) diverges from mirrored GetWithInfo: batch=(%q,%v,%v) ref=(%q,%v,%v)",
					item.Index, item.Key, item.Value, item.Status, item.Err,
					refItem.Value, refItem.Status, refItem.Err)
			}
		}
		if got := cache.KeyMetadata("dup").RequestCount; got != 3 {
			t.Errorf("dup metadata after resume=%d, want 3 occurrences (2 before cancel + 1 after)", got)
		}
		if got := cache.KeyMetadata("ttl5").RequestCount; got != ref.cache.KeyMetadata("ttl5").RequestCount {
			t.Errorf("ttl5 metadata diverges from reference")
		}

		// Heavy follow-up mutations (overwrite, delete, clock jump and forced
		// cleanup) must not change any value slice already returned.
		returnedCopies := make([][]byte, len(all))
		for i, item := range all {
			returnedCopies[i] = append([]byte(nil), item.Value...)
		}
		if err := cache.Set("dup", []byte("DUP-THIRD-WRITE")); err != nil {
			t.Fatalf("Set(dup third): %v", err)
		}
		if err := cache.Delete("ttl5"); err != nil {
			t.Fatalf("Delete(ttl5): %v", err)
		}
		cacheFixture.clock.set(20)
		cache.cleanUp(20)
		for i, item := range all {
			if !bytes.Equal(item.Value, returnedCopies[i]) {
				t.Errorf("returned item at position %d (%q) changed after later writes/cleanup", i, multiGetSeq[i])
			}
		}
		if !bytes.Equal(phaseA[0].Value, []byte("DUP-VALUE")) {
			t.Errorf("phase A snapshot changed after heavy mutations: %q", phaseA[0].Value)
		}
	})

	t.Run("resume_from_every_position", func(t *testing.T) {
		// Resuming from every checkpoint must return exactly the tail and
		// match the table for each global position.
		for from := 0; from <= len(multiGetSeq); from++ {
			t.Run(fmt.Sprintf("from_%d", from), func(t *testing.T) {
				fixture := newMultiGetFixture(t)
				cursor := fixture.cache.NewMultiGetCursorFrom(multiGetSeq, from)
				if cursor.Position() != from || cursor.Len() != len(multiGetSeq) {
					t.Fatalf("cursor Position=%d Len=%d, want %d %d",
						cursor.Position(), cursor.Len(), from, len(multiGetSeq))
				}
				items := drainMultiGetCursor(cursor)
				if want := len(multiGetSeq) - from; len(items) != want {
					t.Fatalf("from=%d: got %d items, want %d", from, len(items), want)
				}
				for j, item := range items {
					checkMultiGetItem(t, from+j, item)
				}
				if cursor.Position() != len(multiGetSeq) {
					t.Errorf("from=%d: Position after drain=%d, want %d", from, cursor.Position(), len(multiGetSeq))
				}
			})
		}
	})

	t.Run("checkpoint_clamping_and_empty_sequence", func(t *testing.T) {
		fixture := newMultiGetFixture(t)
		cache := fixture.cache

		if cursor := cache.NewMultiGetCursorFrom(multiGetSeq, -1); cursor.Position() != 0 {
			t.Errorf("from=-1 clamped Position=%d, want 0", cursor.Position())
		} else {
			item, ok := cursor.Next()
			if !ok || item.Index != 0 || item.Key != multiGetSeq[0] {
				t.Errorf("clamped cursor first Next=(%+v,%v), want position 0", item, ok)
			}
		}

		overflow := cache.NewMultiGetCursorFrom(multiGetSeq, len(multiGetSeq)+10)
		if overflow.Position() != len(multiGetSeq) {
			t.Errorf("from=len+10 Position=%d, want %d", overflow.Position(), len(multiGetSeq))
		}
		if item, ok := overflow.Next(); ok || !isZeroMultiGetItem(item) {
			t.Errorf("overflow cursor Next=(%+v,%v), want zero item,false", item, ok)
		}

		empty := cache.NewMultiGetCursor(nil)
		if empty.Len() != 0 || empty.Position() != 0 {
			t.Errorf("nil sequence cursor Len=%d Position=%d, want 0,0", empty.Len(), empty.Position())
		}
		if item, ok := empty.Next(); ok || !isZeroMultiGetItem(item) {
			t.Errorf("nil cursor Next=(%+v,%v), want zero item,false", item, ok)
		}
		if items := cache.MultiGet(nil); len(items) != 0 {
			t.Errorf("MultiGet(nil) returned %d items, want 0", len(items))
		}

		// Draining an exhausted cursor again stays exhausted and stable.
		cursor := cache.NewMultiGetCursor([]string{"dup"})
		if item, ok := cursor.Next(); !ok || item.Key != "dup" {
			t.Fatalf("single-key cursor Next=(%+v,%v)", item, ok)
		}
		if item, ok := cursor.Next(); ok || !isZeroMultiGetItem(item) {
			t.Errorf("exhausted cursor Next=(%+v,%v), want zero item,false", item, ok)
		}
	})

	t.Run("independent_cursors_concurrent", func(t *testing.T) {
		fixture := newMultiGetFixture(t)
		cache := fixture.cache
		before := cache.Stats()

		const goroutines = 8
		var wg sync.WaitGroup
		for g := 0; g < goroutines; g++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				cursor := cache.NewMultiGetCursor(multiGetSeq)
				items := drainMultiGetCursor(cursor)
				if len(items) != len(multiGetSeq) {
					t.Errorf("concurrent cursor got %d items, want %d", len(items), len(multiGetSeq))
					return
				}
				for i := range multiGetSeq {
					checkMultiGetItem(t, i, items[i])
				}
			}()
		}
		wg.Wait()

		delta := statsDelta(before, cache.Stats())
		wantHits := int64(goroutines * 7)
		wantMisses := int64(goroutines * 3)
		if delta.Hits != wantHits || delta.Misses != wantMisses {
			t.Errorf("concurrent stats delta=%+v, want Hits=%d Misses=%d", delta, wantHits, wantMisses)
		}
	})
}
