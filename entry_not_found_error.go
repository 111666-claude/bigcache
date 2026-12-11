package bigcache

import "errors"

var (
	// ErrEntryNotFound is an error type struct which is returned when entry was not found for provided key
	ErrEntryNotFound = errors.New("Entry not found") //nolint:staticcheck // keep for backward compatibility
	// ErrCacheClosed is returned by every entry point that is called after Close.
	// A closed cache is terminal and cannot be re-activated.
	ErrCacheClosed = errors.New("Cache is closed") //nolint:staticcheck // keep for backward compatibility
	// ErrClosed is an alias for ErrCacheClosed.
	ErrClosed = ErrCacheClosed
)
