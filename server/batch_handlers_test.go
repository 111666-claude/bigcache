package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/allegro/bigcache/v3"
)

// batchRequestItem mirrors the wire format of one batch entry.
type batchRequestItem struct {
	Key   string `json:"key"`
	Value string `json:"value"`
}

func batchBody(t *testing.T, items []batchRequestItem) []byte {
	t.Helper()
	raw, err := json.Marshal(items)
	if err != nil {
		t.Fatalf("cannot marshal batch: %s", err)
	}
	return raw
}

func b64(value string) string {
	return base64.StdEncoding.EncodeToString([]byte(value))
}

// decodeBatchResponse reads the recorder body as raw bytes.
func recorderBody(t *testing.T, rr *httptest.ResponseRecorder) []byte {
	t.Helper()
	raw, err := io.ReadAll(rr.Result().Body)
	if err != nil {
		t.Fatalf("cannot read response body: %s", err)
	}
	return raw
}

// newIsolatedBatchCache replaces the package-level cache with an isolated
// instance whose keys cannot collide with the other server tests.
func newIsolatedBatchCache(t *testing.T) *bigcache.BigCache {
	t.Helper()
	isolated, err := bigcache.New(context.Background(), bigcache.Config{
		Shards:             64,
		LifeWindow:         10 * time.Minute,
		MaxEntriesInWindow: 1000 * 10 * 60,
		MaxEntrySize:       500,
		HardMaxCacheSize:   8192,
	})
	if err != nil {
		t.Fatalf("cannot create isolated cache: %s", err)
	}
	previous := cache
	cache = isolated
	t.Cleanup(func() { cache = previous })
	return isolated
}

func TestBatchPutFixedSampleCommitsOneGeneration(t *testing.T) {
	c := newIsolatedBatchCache(t)
	const prefix = "batch-fixed-"

	// pre-existing key that the batch will overwrite.
	if err := c.Set(prefix+"existing", []byte("old")); err != nil {
		t.Fatalf("seed error: %s", err)
	}
	beforeStats := c.Stats()
	beforeLen := c.Len()

	// Fixed sample: an overwrite, a brand-new key, a duplicated key, and an
	// illegal empty-key item in the middle of the batch.
	items := []batchRequestItem{
		{Key: prefix + "existing", Value: b64("new")},
		{Key: prefix + "created", Value: b64("fresh")},
		{Key: prefix + "dup", Value: b64("first")},
		{Key: "", Value: b64("illegal-middle")},
		{Key: prefix + "dup", Value: b64("last")},
	}
	req := httptest.NewRequest(http.MethodPut, testBaseString+batchPutPath, bytes.NewReader(batchBody(t, items)))
	rr := httptest.NewRecorder()
	batchPutHandler(rr, req)

	if rr.Result().StatusCode != http.StatusBadRequest {
		t.Fatalf("want 400 for the illegal middle item, got %d", rr.Result().StatusCode)
	}

	// Gate 2 — no half-batch is published: keys written before the illegal item
	// must not exist, the overwritten key keeps its old value, and the cache
	// length is unchanged.
	if _, err := c.Get(prefix + "created"); !errors.Is(err, bigcache.ErrEntryNotFound) {
		t.Errorf("created key must not be committed, got err=%v", err)
	}
	if _, err := c.Get(prefix + "dup"); !errors.Is(err, bigcache.ErrEntryNotFound) {
		t.Errorf("duplicate key must not be committed, got err=%v", err)
	}
	existing, err := c.Get(prefix + "existing")
	if err != nil {
		t.Fatalf("overwritten key must remain readable: %s", err)
	}
	if string(existing) != "old" {
		t.Errorf("overwritten key mutated: want old, got %q", existing)
	}
	if c.Len() != beforeLen {
		t.Errorf("cache length changed on failed batch: want %d, got %d", beforeLen, c.Len())
	}
	// Only read-path counters may have moved because of the Gets above.
	afterStats := c.Stats()
	if afterStats.DelHits != beforeStats.DelHits ||
		afterStats.DelMisses != beforeStats.DelMisses ||
		afterStats.Collisions != beforeStats.Collisions {
		t.Errorf("write-path stats changed after a rejected batch: before=%+v after=%+v", beforeStats, afterStats)
	}

	// Correct the request (drop the illegal item) and retry: it must succeed
	// deterministically.
	valid := []batchRequestItem{
		{Key: prefix + "existing", Value: b64("new")},
		{Key: prefix + "created", Value: b64("fresh")},
		{Key: prefix + "dup", Value: b64("first")},
		{Key: prefix + "dup", Value: b64("last")},
	}
	retryReq := httptest.NewRequest(http.MethodPut, testBaseString+batchPutPath, bytes.NewReader(batchBody(t, valid)))
	retryRR := httptest.NewRecorder()
	batchPutHandler(retryRR, retryReq)
	if retryRR.Result().StatusCode != http.StatusCreated {
		t.Fatalf("want 201 on corrected batch, got %d: %s", retryRR.Result().StatusCode, recorderBody(t, retryRR))
	}

	// Gate 1 — the successful batch reads identically through the core API and
	// the HTTP API, including last-write-wins on the duplicate key.
	expected := map[string]string{
		prefix + "existing": "new",
		prefix + "created":  "fresh",
		prefix + "dup":      "last",
	}
	for key, want := range expected {
		coreValue, err := c.Get(key)
		if err != nil {
			t.Fatalf("core Get(%q) error: %s", key, err)
		}
		if string(coreValue) != want {
			t.Errorf("core Get(%q): want %q, got %q", key, want, coreValue)
		}

		httpReq := httptest.NewRequest(http.MethodGet, testBaseString+cachePath+key, nil)
		httpRR := httptest.NewRecorder()
		getCacheHandler(httpRR, httpReq)
		if httpRR.Result().StatusCode != http.StatusOK {
			t.Fatalf("HTTP Get(%q) status: want 200, got %d", key, httpRR.Result().StatusCode)
		}
		if string(recorderBody(t, httpRR)) != want {
			t.Errorf("HTTP Get(%q): want %q, got %q", key, want, recorderBody(t, httpRR))
		}
	}

	// Stats remain internally consistent: the same successful generation is
	// visible through the stats endpoint and the cache length.
	statsReq := httptest.NewRequest(http.MethodGet, testBaseString+statsPath, nil)
	statsRR := httptest.NewRecorder()
	getCacheStatsHandler(statsRR, statsReq)
	if statsRR.Result().StatusCode != http.StatusOK {
		t.Fatalf("stats status: want 200, got %d", statsRR.Result().StatusCode)
	}
	var liveStats bigcache.Stats
	if err := json.NewDecoder(statsRR.Result().Body).Decode(&liveStats); err != nil {
		t.Fatalf("cannot decode stats: %s", err)
	}
	if liveStats != c.Stats() {
		t.Errorf("stats endpoint %+v differs from core stats %+v", liveStats, c.Stats())
	}
	if c.Len() != beforeLen+2 { // existing overwritten, two new keys
		t.Errorf("post-commit length: want %d, got %d", beforeLen+2, c.Len())
	}
}

func TestBatchPutRejectsMalformedJSON(t *testing.T) {
	c := newIsolatedBatchCache(t)
	beforeLen := c.Len()

	req := httptest.NewRequest(http.MethodPut, testBaseString+batchPutPath, bytes.NewReader([]byte("{not json")))
	rr := httptest.NewRecorder()
	batchPutHandler(rr, req)

	if rr.Result().StatusCode != http.StatusBadRequest {
		t.Errorf("want 400 for malformed JSON, got %d", rr.Result().StatusCode)
	}
	if c.Len() != beforeLen {
		t.Errorf("malformed request changed the cache: length %d -> %d", beforeLen, c.Len())
	}
}

func TestBatchPutRejectsInvalidBase64AndEmptyBatch(t *testing.T) {
	c := newIsolatedBatchCache(t)

	invalid := []batchRequestItem{{Key: "batch-bad-b64", Value: "not base64!!"}}
	req := httptest.NewRequest(http.MethodPut, testBaseString+batchPutPath, bytes.NewReader(batchBody(t, invalid)))
	rr := httptest.NewRecorder()
	batchPutHandler(rr, req)
	if rr.Result().StatusCode != http.StatusBadRequest {
		t.Errorf("want 400 for invalid base64, got %d", rr.Result().StatusCode)
	}
	if _, err := c.Get("batch-bad-b64"); !errors.Is(err, bigcache.ErrEntryNotFound) {
		t.Errorf("invalid base64 entry must not be stored, err=%v", err)
	}

	emptyReq := httptest.NewRequest(http.MethodPut, testBaseString+batchPutPath, bytes.NewReader([]byte("[]")))
	emptyRR := httptest.NewRecorder()
	batchPutHandler(emptyRR, emptyReq)
	if emptyRR.Result().StatusCode != http.StatusBadRequest {
		t.Errorf("want 400 for an empty batch, got %d", emptyRR.Result().StatusCode)
	}
}

func TestBatchPutBrokenStreamNeverCommits(t *testing.T) {
	c := newIsolatedBatchCache(t)
	if err := c.Set("batch-stream-keep", []byte("preserved")); err != nil {
		t.Fatalf("seed error: %s", err)
	}

	// A body that errors mid-read: the handler must fail before touching the
	// cache, so no unconfirmed batch can commit.
	req := httptest.NewRequest(http.MethodPut, testBaseString+batchPutPath, errReader(0))
	rr := httptest.NewRecorder()
	batchPutHandler(rr, req)

	if rr.Result().StatusCode != http.StatusInternalServerError {
		t.Errorf("want 500 for a broken request stream, got %d", rr.Result().StatusCode)
	}
	if c.Len() != 1 {
		t.Errorf("broken stream must not change cache length, got %d", c.Len())
	}
	kept, err := c.Get("batch-stream-keep")
	if err != nil {
		t.Fatalf("existing entry must survive the broken stream: %s", err)
	}
	if string(kept) != "preserved" {
		t.Errorf("existing entry mutated: want preserved, got %q", kept)
	}
}

func TestBatchPutAbandonsWhenClientDisconnects(t *testing.T) {
	c := newIsolatedBatchCache(t)
	if err := c.Set("batch-disconnect-keep", []byte("preserved")); err != nil {
		t.Fatalf("seed error: %s", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel() // client is already gone before the handler reaches the commit gate.

	items := []batchRequestItem{{Key: "batch-disconnect-new", Value: b64("never")}}
	req := httptest.NewRequest(http.MethodPut, testBaseString+batchPutPath, bytes.NewReader(batchBody(t, items))).WithContext(ctx)
	rr := httptest.NewRecorder()
	batchPutHandler(rr, req)

	if rr.Result().StatusCode != http.StatusServiceUnavailable {
		t.Errorf("want 503 for a disconnected client, got %d", rr.Result().StatusCode)
	}
	if _, err := c.Get("batch-disconnect-new"); !errors.Is(err, bigcache.ErrEntryNotFound) {
		t.Errorf("unacknowledged batch must not commit, err=%v", err)
	}
	kept, err := c.Get("batch-disconnect-keep")
	if err != nil {
		t.Fatalf("existing entry must survive the disconnect: %s", err)
	}
	if string(kept) != "preserved" {
		t.Errorf("existing entry mutated: want preserved, got %q", kept)
	}
}

func TestBatchPutMethodNotAllowed(t *testing.T) {
	newIsolatedBatchCache(t)
	req := httptest.NewRequest(http.MethodGet, testBaseString+batchPutPath, nil)
	rr := httptest.NewRecorder()
	batchPutHandler(rr, req)
	if rr.Result().StatusCode != http.StatusMethodNotAllowed {
		t.Errorf("want 405 for GET on the batch endpoint, got %d", rr.Result().StatusCode)
	}
}

func TestSingleKeyPutStillReturns201AndVisibleValue(t *testing.T) {
	c := newIsolatedBatchCache(t)

	// The batch work must not change single-key PUT behaviour: same status code
	// and the same immediately visible value.
	req := httptest.NewRequest(http.MethodPut, testBaseString+cachePath+"batch-single-put", bytes.NewReader([]byte("solo")))
	rr := httptest.NewRecorder()
	putCacheHandler(rr, req)
	if rr.Result().StatusCode != http.StatusCreated {
		t.Fatalf("single-key PUT want 201, got %d", rr.Result().StatusCode)
	}

	coreValue, err := c.Get("batch-single-put")
	if err != nil {
		t.Fatalf("core cannot read single-key PUT: %s", err)
	}
	if string(coreValue) != "solo" {
		t.Errorf("single-key PUT value: want solo, got %q", coreValue)
	}

	getReq := httptest.NewRequest(http.MethodGet, testBaseString+cachePath+"batch-single-put", nil)
	getRR := httptest.NewRecorder()
	getCacheHandler(getRR, getReq)
	if getRR.Result().StatusCode != http.StatusOK || string(recorderBody(t, getRR)) != "solo" {
		t.Errorf("HTTP GET after single-key PUT mismatch: status=%d body=%q", getRR.Result().StatusCode, recorderBody(t, getRR))
	}
}

func TestBatchPutBinaryRoundTrip(t *testing.T) {
	c := newIsolatedBatchCache(t)

	payload := []byte{0x00, 0x01, 0x02, 0xff, 'b', 'i', 'n'}
	items := []batchRequestItem{{Key: "batch-binary", Value: base64.StdEncoding.EncodeToString(payload)}}
	req := httptest.NewRequest(http.MethodPut, testBaseString+batchPutPath, bytes.NewReader(batchBody(t, items)))
	rr := httptest.NewRecorder()
	batchPutHandler(rr, req)
	if rr.Result().StatusCode != http.StatusCreated {
		t.Fatalf("binary batch want 201, got %d", rr.Result().StatusCode)
	}
	got, err := c.Get("batch-binary")
	if err != nil {
		t.Fatalf("binary entry not stored: %s", err)
	}
	if !bytes.Equal(got, payload) {
		t.Errorf("binary round-trip mismatch: want %v, got %v", payload, got)
	}
}
