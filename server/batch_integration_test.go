package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/allegro/bigcache/v3"
)

// newBatchIntegrationServer wires the production mux against an isolated cache
// and returns a real listening test server exercising the full HTTP stack.
func newBatchIntegrationServer(t *testing.T) (*httptest.Server, *bigcache.BigCache) {
	t.Helper()
	isolated, err := bigcache.New(context.Background(), bigcache.Config{
		Shards:             64,
		LifeWindow:         10 * time.Minute,
		MaxEntriesInWindow: 1000 * 10 * 60,
		MaxEntrySize:       500,
		HardMaxCacheSize:   8192,
	})
	if err != nil {
		t.Fatalf("cannot create cache: %s", err)
	}
	previous := cache
	cache = isolated
	t.Cleanup(func() { cache = previous })

	mux := http.NewServeMux()
	mux.Handle(batchPutPath, http.HandlerFunc(batchPutHandler))
	mux.Handle(cachePath, cacheIndexHandler())
	mux.Handle(statsPath, statsIndexHandler())
	server := httptest.NewServer(mux)
	t.Cleanup(server.Close)
	return server, isolated
}

func TestIntegrationBatchAtomicOverRealHTTP(t *testing.T) {
	server, c := newBatchIntegrationServer(t)
	const prefix = "integration-"

	if err := c.Set(prefix+"existing", []byte("old")); err != nil {
		t.Fatalf("seed error: %s", err)
	}

	put := func(items []batchRequestItem) *http.Response {
		t.Helper()
		body, err := json.Marshal(items)
		if err != nil {
			t.Fatalf("marshal: %s", err)
		}
		req, err := http.NewRequest(http.MethodPut, server.URL+batchPutPath, bytes.NewReader(body))
		if err != nil {
			t.Fatalf("build batch request: %s", err)
		}
		req.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("batch request failed: %s", err)
		}
		return resp
	}

	// A batch whose illegal middle item must reject the whole request.
	bad := put([]batchRequestItem{
		{Key: prefix + "new-a", Value: b64("a")},
		{Key: "", Value: b64("illegal")},
		{Key: prefix + "new-b", Value: b64("b")},
	})
	if bad.StatusCode != http.StatusBadRequest {
		t.Fatalf("illegal batch want 400, got %d", bad.StatusCode)
	}
	bad.Body.Close()
	for _, key := range []string{prefix + "new-a", prefix + "new-b"} {
		if _, err := c.Get(key); !errors.Is(err, bigcache.ErrEntryNotFound) {
			t.Errorf("%q must not be committed, err=%v", key, err)
		}
	}

	// Corrected batch commits with 201.
	good := put([]batchRequestItem{
		{Key: prefix + "existing", Value: b64("new")},
		{Key: prefix + "new-a", Value: b64("a")},
		{Key: prefix + "dup", Value: b64("first")},
		{Key: prefix + "dup", Value: b64("last")},
	})
	if good.StatusCode != http.StatusCreated {
		body, _ := io.ReadAll(good.Body)
		t.Fatalf("valid batch want 201, got %d: %s", good.StatusCode, body)
	}
	good.Body.Close()

	// Core and HTTP entry points return the same committed generation.
	for key, want := range map[string]string{
		prefix + "existing": "new",
		prefix + "new-a":    "a",
		prefix + "dup":      "last",
	} {
		coreValue, err := c.Get(key)
		if err != nil {
			t.Fatalf("core Get(%q): %s", key, err)
		}
		resp, err := http.Get(server.URL + cachePath + key)
		if err != nil {
			t.Fatalf("http Get(%q): %s", key, err)
		}
		httpValue, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if string(coreValue) != want || string(httpValue) != want {
			t.Errorf("key %q divergence: core=%q http=%q want=%q", key, coreValue, httpValue, want)
		}
	}

	// Stats endpoint is live and consistent.
	resp, err := http.Get(server.URL + statsPath)
	if err != nil {
		t.Fatalf("stats request: %s", err)
	}
	var stats bigcache.Stats
	if err := json.NewDecoder(resp.Body).Decode(&stats); err != nil {
		t.Fatalf("decode stats: %s", err)
	}
	resp.Body.Close()
	if stats != c.Stats() {
		t.Errorf("stats endpoint %+v != core stats %+v", stats, c.Stats())
	}
}

func TestIntegrationHalfClosedConnectionNeverCommits(t *testing.T) {
	server, c := newBatchIntegrationServer(t)

	if err := c.Set("integration-keep", []byte("preserved")); err != nil {
		t.Fatalf("seed error: %s", err)
	}

	// Open a raw TCP connection, send only the first bytes of a batch then
	// hard-close. The server must observe the broken stream and never commit.
	conn, err := net.DialTimeout("tcp", strings.TrimPrefix(server.URL, "http://"), 5*time.Second)
	if err != nil {
		t.Fatalf("dial: %s", err)
	}
	partial := `[{"key":"integration-leaked","value":"` + base64.StdEncoding.EncodeToString([]byte("x"))
	if _, err := conn.Write([]byte("PUT " + batchPutPath + " HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 200\r\n\r\n" + partial)); err != nil {
		t.Fatalf("write: %s", err)
	}
	if err := conn.Close(); err != nil {
		t.Fatalf("close: %s", err)
	}

	// Give the server a moment to process the failed read, then prove nothing
	// was published and the old generation is intact.
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if _, err := c.Get("integration-leaked"); err != nil {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if _, err := c.Get("integration-leaked"); !errors.Is(err, bigcache.ErrEntryNotFound) {
		t.Fatalf("half-closed connection published an unacknowledged batch, err=%v", err)
	}
	kept, err := c.Get("integration-keep")
	if err != nil {
		t.Fatalf("existing entry lost: %s", err)
	}
	if string(kept) != "preserved" {
		t.Errorf("existing entry mutated: want preserved, got %q", kept)
	}
}

func TestIntegrationSingleKeyPutUnchanged(t *testing.T) {
	server, c := newBatchIntegrationServer(t)

	req, err := http.NewRequest(http.MethodPut, server.URL+cachePath+"integration-solo", strings.NewReader("solo-value"))
	if err != nil {
		t.Fatalf("build request: %s", err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("single-key PUT: %s", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusCreated {
		t.Fatalf("single-key PUT want 201, got %d", resp.StatusCode)
	}
	got, err := c.Get("integration-solo")
	if err != nil || string(got) != "solo-value" {
		t.Fatalf("single-key PUT not visible via core: value=%q err=%v", got, err)
	}
}
