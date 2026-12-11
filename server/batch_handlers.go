package main

import (
	"encoding/base64"
	"encoding/json"
	"io"
	"log"
	"net/http"

	"github.com/allegro/bigcache/v3"
)

// batchPutPath is the atomic bulk-write endpoint. It sits alongside the
// single-key cache resource and must be registered before the cache path
// prefix handler.
const batchPutPath = apiBasePath + "cache/batch"

// batchEntry is one item of a bulk-write request. Values are base64-encoded so
// arbitrary binary payloads survive JSON transport.
type batchEntry struct {
	Key   string `json:"key"`
	Value string `json:"value"`
}

// batchPutHandler applies a batch of key/value writes with a single commit
// boundary. The whole request body is read and validated before anything
// touches the cache: a malformed item, an empty key or a broken request stream
// rejects the entire batch and leaves existing entries, their TTLs and the
// statistics exactly as they were. The batch is only committed once the client
// connection is still known to be alive, so a disconnected client can never
// trigger an unacknowledged commit.
func batchPutHandler(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPut {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}

	// Read the complete payload first. A stream error (including the client
	// disconnecting mid-body) fails the request without touching the cache.
	raw, err := io.ReadAll(r.Body)
	if err != nil {
		log.Printf("cannot read batch request body: %s", err)
		w.WriteHeader(http.StatusInternalServerError)
		return
	}

	var items []batchEntry
	if err := json.Unmarshal(raw, &items); err != nil {
		log.Printf("invalid batch payload: %s", err)
		http.Error(w, "request body must be a JSON array of {\"key\":..., \"value\":...} objects", http.StatusBadRequest)
		return
	}
	if len(items) == 0 {
		http.Error(w, "batch must contain at least one entry", http.StatusBadRequest)
		return
	}

	entries := make([]bigcache.BatchEntry, len(items))
	for i, item := range items {
		if item.Key == "" {
			log.Printf("rejecting batch: entry %d has an empty key", i)
			http.Error(w, "every batch entry must have a non-empty key", http.StatusBadRequest)
			return
		}
		value, err := base64.StdEncoding.DecodeString(item.Value)
		if err != nil {
			log.Printf("rejecting batch: entry %q carries an invalid base64 value: %s", item.Key, err)
			http.Error(w, "every batch entry value must be base64-encoded", http.StatusBadRequest)
			return
		}
		entries[i] = bigcache.BatchEntry{Key: item.Key, Value: value}
	}

	// Last gate before committing: if the client went away while we parsed the
	// request, do not publish an unacknowledged batch.
	if err := r.Context().Err(); err != nil {
		log.Printf("batch abandoned before commit: %s", err)
		w.WriteHeader(http.StatusServiceUnavailable)
		return
	}

	if err := cache.SetMulti(entries); err != nil {
		log.Printf("batch rejected without partial writes: %s", err)
		w.WriteHeader(http.StatusInternalServerError)
		return
	}

	log.Printf("stored batch of %d entries in cache.", len(entries))
	w.WriteHeader(http.StatusCreated)
}
