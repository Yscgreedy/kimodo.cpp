package main

import (
	"encoding/binary"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
)

const maxClipFrames = 18_000 // ten minutes at the writer's fixed 30 FPS

func readClipStream(path string, maxFloats int) ([]float32, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Size() <= 0 || info.Size()%4 != 0 || info.Size() > int64(maxFloats)*4 {
		return nil, fmt.Errorf("%s: expected a nonempty regular float32 stream of at most %d floats", path, maxFloats)
	}
	data, err := io.ReadAll(io.LimitReader(f, info.Size()+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) != info.Size() {
		return nil, fmt.Errorf("%s: stream changed while reading", path)
	}
	values := make([]float32, len(data)/4)
	for i := range values {
		v := math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, fmt.Errorf("%s: non-finite value at index %d", path, i)
		}
		values[i] = v
	}
	return values, nil
}

func exportClip(args []string, stderr io.Writer) error {
	flags := flag.NewFlagSet("export-clip", flag.ContinueOnError)
	flags.SetOutput(stderr)
	key := flags.String("skeleton", "", "explicit skeleton: g1skel34, soma30 or smplx22")
	src := flags.String("motion-dir", "", "directory containing the two native .f32 streams")
	out := flags.String("output", "", "new node-only animation GLB (never overwritten)")
	if err := flags.Parse(args); err != nil {
		return err
	}
	skeleton, ok := skeletonDefinitions[*key]
	if flags.NArg() != 0 || !ok || *src == "" || *out == "" {
		return fmt.Errorf("provide --skeleton {g1skel34,soma30,smplx22}, --motion-dir and --output; no positional arguments")
	}
	roots, err := readClipStream(filepath.Join(*src, "root_positions.f32"), maxClipFrames*3)
	if err != nil {
		return err
	}
	if len(roots)%3 != 0 {
		return fmt.Errorf("root stream must have three floats per frame")
	}
	frames := len(roots) / 3
	expected := frames * len(skeleton.parents) * 4
	rotations, err := readClipStream(filepath.Join(*src, "local_rotations_xyzw.f32"), expected)
	if err != nil {
		return err
	}
	if len(rotations) != expected {
		return fmt.Errorf("%s: expected %d rotation floats for %d frames; got %d", *key, expected, frames, len(rotations))
	}
	for i := 0; i < len(rotations); i += 4 {
		normSq := 0.
		for _, c := range rotations[i : i+4] {
			normSq += float64(c) * float64(c)
		}
		if math.Abs(normSq-1) > 0.002 {
			return fmt.Errorf("non-unit rotation at frame %d joint %d", i/4/len(skeleton.parents), i/4%len(skeleton.parents))
		}
	}

	tmp, err := os.CreateTemp(filepath.Dir(*out), ".kimodo-export-*.glb")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	if err = tmp.Close(); err != nil {
		return err
	}
	if err = writeSkeletonGLB(tmp.Name(), roots, rotations, skeleton); err != nil {
		return err
	}
	if err = os.Link(tmp.Name(), *out); err != nil {
		return fmt.Errorf("publish new clip: %w", err)
	}
	return nil
}
