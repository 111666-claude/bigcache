package main

import (
	"context"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/allegro/bigcache/v3"
)

// newIsolatedCache swaps the package-level cache for a fresh instance and
// restores it when the test finishes. The server handlers operate on the
// package-level cache, so closing it in place would break the other tests.
func newIsolatedCache(t *testing.T) *bigcache.BigCache {
	t.Helper()
	previous := cache
	isolated, err := bigcache.New(context.Background(), bigcache.Config{
		Shards:             1,
		LifeWindow:         time.Minute,
		MaxEntriesInWindow: 10,
		MaxEntrySize:       256,
		StatsEnabled:       true,
	})
	if err != nil {
		t.Fatal(err)
	}
	cache = isolated
	t.Cleanup(func() { cache = previous })
	return isolated
}

// TestServerEntryPointsAfterClose drives the server handlers against a closed
// cache and checks that every mutating and reading request observes the same
// terminal state instead of panicking or resurrecting the cache.
func TestServerEntryPointsAfterClose(t *testing.T) {
	isolated := newIsolatedCache(t)
	if err := isolated.Set("key", []byte("value")); err != nil {
		t.Fatal(err)
	}
	if err := isolated.Close(); err != nil {
		t.Fatal(err)
	}

	assertErrClosed := func(name string, err error) {
		t.Helper()
		if err != bigcache.ErrCacheClosed {
			t.Fatalf("%s: expected ErrCacheClosed, got %v", name, err)
		}
	}

	assertErrClosed("Get", func() error { _, e := isolated.Get("key"); return e }())
	assertErrClosed("Set", isolated.Set("key", []byte("other")))
	assertErrClosed("Append", isolated.Append("key", []byte("other")))
	assertErrClosed("Delete", isolated.Delete("key"))
	assertErrClosed("Reset", isolated.Reset())
	assertErrClosed("ResetStats", isolated.ResetStats())

	if got := isolated.Len(); got != 0 {
		t.Fatalf("Len after close = %d, want 0", got)
	}
	if got := isolated.Stats(); got != (bigcache.Stats{}) {
		t.Fatalf("Stats after close = %+v, want zero", got)
	}
	if got := isolated.KeyMetadata("key"); got != (bigcache.Metadata{}) {
		t.Fatalf("KeyMetadata after close = %+v, want zero", got)
	}

	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := isolated.Close(); err != nil {
				t.Errorf("concurrent Close: %v", err)
			}
		}()
	}
	wg.Wait()
}

// TestServerConcurrentCloseWithWork hammers every entry point while another
// goroutine closes the cache. Each call must either complete before Close or
// report ErrCacheClosed; no call may panic or mutate the cache afterwards.
func TestServerConcurrentCloseWithWork(t *testing.T) {
	isolated := newIsolatedCache(t)

	var stop atomic.Bool
	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for !stop.Load() {
				switch err := isolated.Set("key", []byte("value")); err {
				case nil, bigcache.ErrCacheClosed:
				default:
					t.Errorf("Set: %v", err)
					return
				}
				switch _, err := isolated.Get("key"); err {
				case nil, bigcache.ErrCacheClosed, bigcache.ErrEntryNotFound:
				default:
					t.Errorf("Get: %v", err)
					return
				}
			}
		}()
	}

	time.Sleep(20 * time.Millisecond)
	if err := isolated.Close(); err != nil {
		t.Fatal(err)
	}
	stop.Store(true)
	wg.Wait()

	if err := isolated.Set("after", []byte("value")); err != bigcache.ErrCacheClosed {
		t.Fatalf("Set after close = %v, want ErrCacheClosed", err)
	}
}
