package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"io"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func clipFixture(t *testing.T, skeleton string) (string, []float32, []float32) {
	t.Helper()
	src := t.TempDir()
	roots := []float32{.25, .5, -1, .5, .55, -1.5, .75, .5, -1.75, 1, .45, -2}
	joints := len(skeletonDefinitions[skeleton].parents)
	rot := make([]float32, len(roots)/3*joints*4)
	for i := 0; i < len(rot); i += 4 {
		theta := float64(i/4+1) / 200
		rot[i+1], rot[i+3] = float32(math.Sin(theta)), float32(math.Cos(theta))
	}
	for name, values := range map[string][]float32{"root_positions.f32": roots, "local_rotations_xyzw.f32": rot} {
		if err := writeF32(filepath.Join(src, name), values); err != nil {
			t.Fatal(err)
		}
	}
	return src, roots, rot
}
func TestOfflineClip(t *testing.T) {
	for _, key := range []string{"g1skel34", "soma30", "smplx22"} {
		t.Run(key, func(t *testing.T) {
			src, roots, rot := clipFixture(t, key)
			out := filepath.Join(t.TempDir(), "clip.glb")
			if err := exportClip([]string{"--skeleton", key, "--motion-dir", src, "--output", out}, io.Discard); err != nil {
				t.Fatal(err)
			}
			b, err := os.ReadFile(out)
			if err != nil {
				t.Fatal(err)
			}
			n := int(binary.LittleEndian.Uint32(b[12:]))
			var d struct {
				Extras struct {
					Skeleton string
					FPS      int
					Order    string `json:"rotation_order"`
				}
				Nodes       []struct{ Name string }
				Accessors   []gltfAccessor
				BufferViews []gltfBufferView
				Meshes      []json.RawMessage
			}
			if err = json.Unmarshal(b[20:20+n], &d); err != nil {
				t.Fatal(err)
			}
			joints := len(skeletonDefinitions[key].parents)
			if d.Extras.Skeleton != key || d.Extras.FPS != 30 || d.Extras.Order != "xyzw" || len(d.Nodes) != joints || len(d.Meshes) != 0 || len(d.Accessors) != joints+2 {
				t.Fatalf("wrong structure: %s", key)
			}
			for i, node := range d.Nodes {
				if node.Name != skeletonDefinitions[key].names[i] {
					t.Fatal(i, node.Name)
				}
			}
			bins := b[20+n+8:]
			track := func(a int) []byte {
				v := d.BufferViews[d.Accessors[a].BufferView]
				return bins[v.ByteOffset : v.ByteOffset+v.ByteLength]
			}
			time := d.Accessors[0]
			if len(time.Min) != 1 || len(time.Max) != 1 || time.Min[0] != 0 || time.Max[0] != .1 {
				t.Fatal("time bounds", time)
			}
			if !bytes.Equal(track(1), appendF32(nil, roots)) {
				t.Fatal("changed root positions")
			}
			for j := 0; j < joints; j++ {
				var want []byte
				for frame := 0; frame < 4; frame++ {
					i := (frame*joints + j) * 4
					want = appendF32(want, rot[i:i+4])
				}
				if !bytes.Equal(track(j+2), want) {
					t.Fatal("changed local joint track", j)
				}
			}
		})
	}
}
func TestOfflineClipRejectsWithoutPublishing(t *testing.T) {
	for _, name := range []string{"unknown-skeleton", "wrong-skeleton", "missing", "trailing-byte", "partial-frame", "short-rotations", "nonfinite-root", "nonfinite-rotation", "nonunit", "oversized", "existing", "missing-parent"} {
		t.Run(name, func(t *testing.T) {
			key := "g1skel34"
			src, roots, rot := clipFixture(t, key)
			out := filepath.Join(t.TempDir(), "clip.glb")
			rp, rq := filepath.Join(src, "root_positions.f32"), filepath.Join(src, "local_rotations_xyzw.f32")
			var err error
			switch name {
			case "unknown-skeleton":
				key = "g1"
			case "wrong-skeleton":
				key = "soma30"
			case "missing":
				err = os.Remove(rq)
			case "trailing-byte":
				err = os.WriteFile(rp, []byte{0}, 0600)
			case "partial-frame":
				err = writeF32(rp, roots[:len(roots)-1])
			case "short-rotations":
				err = writeF32(rq, rot[:len(rot)-4])
			case "nonfinite-root":
				roots[0] = float32(math.NaN())
				err = writeF32(rp, roots)
			case "nonfinite-rotation":
				rot[6] = float32(math.Inf(-1))
				err = writeF32(rq, rot)
			case "nonunit":
				rot[0] = 2
				err = writeF32(rq, rot)
			case "oversized":
				err = os.Truncate(rp, int64(maxClipFrames+1)*12)
			case "existing":
				err = os.WriteFile(out, []byte("sentinel"), 0600)
			case "missing-parent":
				out = filepath.Join(out, "clip.glb")
			}
			if err != nil {
				t.Fatal(err)
			}
			if err = exportClip([]string{"--skeleton", key, "--motion-dir", src, "--output", out}, io.Discard); err == nil {
				t.Fatal("accepted invalid input")
			}
			if name == "existing" {
				b, e := os.ReadFile(out)
				if e != nil || string(b) != "sentinel" {
					t.Fatal("overwrote existing file")
				}
			} else if _, e := os.Lstat(out); !errors.Is(e, os.ErrNotExist) {
				t.Fatalf("unexpected destination state: %v", e)
			}
			tmp, _ := filepath.Glob(filepath.Join(filepath.Dir(out), ".kimodo-export-*"))
			if len(tmp) > 0 {
				t.Fatal("left temp files", tmp)
			}
		})
	}
	if err := exportClip([]string{"--help"}, io.Discard); !errors.Is(err, flag.ErrHelp) {
		t.Fatal("help", err)
	}
}
