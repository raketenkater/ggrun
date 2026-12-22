package detect

import (
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"
)

const (
	resNV0  = "0000:0a:00.0"
	resNV1  = "0000:0b:00.0"
	resAMD0 = "0000:19:00.0"
	resAMD1 = "0000:1a:00.0"

	resUUID0 = "GPU-00000000-1111-2222-3333-444444444444"
	resUUID1 = "GPU-AAAAAAAA-bbbb-cccc-dddd-eeeeeeeeeeee"
)

func TestParseReservedGPUs(t *testing.T) {
	got, err := ParseReservedGPUs(" " + resUUID1 + " , PCI:00000000:0A:00.0 ,")
	want := []ReservedGPU{
		{Text: resUUID1, UUID: "aaaaaaaabbbbccccddddeeeeeeeeeeee"},
		{Text: "PCI:00000000:0A:00.0", Address: resNV0},
	}
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Errorf("parsed %+v, %v", got, err)
	}
	if got, err := ParseReservedGPUs(" "); got != nil || err != nil {
		t.Errorf("an empty value reserves %+v, %v", got, err)
	}
	// An entry that could be read as nothing would leave the card unprotected.
	for _, bad := range []string{"0", "nvidia", "amd:0", "pci:", "pci:zz", "GPU-1234", resNV0, resUUID0 + "0", resUUID0 + ",1"} {
		if got, err := ParseReservedGPUs(bad); err == nil || !strings.Contains(err.Error(), "pci:0000:0c:00.0") {
			t.Errorf("%q: %+v, %v", bad, got, err)
		}
	}
}

func reservedFixture(nvidia []string, inventory ...PCIDisplay) (*Capabilities, []PCIDisplay) {
	caps := &Capabilities{OS: "linux"}
	for i, address := range nvidia {
		// nvidia-smi prints a domain of eight digits.
		caps.GPUs = append(caps.GPUs, GPU{Index: i, Name: "NVIDIA Test", VRAMTotalMB: 24576, PCIBusID: "0000" + strings.ToUpper(address)})
	}
	return caps, inventory
}

func resCard(vendor, address, driver string) PCIDisplay {
	return PCIDisplay{Address: address, Vendor: vendor, Driver: driver, Name: vendor + " card", VRAMTotalMB: 32752, VRAMUsedMB: 10, LinkGen: 3, LinkWidth: 8}
}

func TestReserveGPUs(t *testing.T) {
	nv0, nv1 := resCard("nvidia", resNV0, "nvidia"), resCard("nvidia", resNV1, "nvidia")
	amd0, amd1 := resCard("amd", resAMD0, "amdgpu"), resCard("amd", resAMD1, "amdgpu")
	bmc := resCard("ast", "0000:01:00.0", "ast")
	two := map[string]string{uuidKey(resUUID0): resNV0, uuidKey(resUUID1): resNV1}
	for _, c := range []struct {
		name      string
		value     string
		nvidia    []string // what nvidia-smi reports
		unknown   string   // GPUStateUnknown
		inventory []PCIDisplay
		uuids     map[string]string // nil: nvidia-smi does not answer
		amd       []string
		left      []int
		none      bool
		reserved  []string
		note      string // in one note; "" wants none
	}{
		{name: "the only NVIDIA card", value: resUUID0, nvidia: []string{resNV0}, inventory: []PCIDisplay{bmc, nv0, amd0, amd1},
			uuids: two, amd: []string{resAMD0, resAMD1}, reserved: []string{resNV0}},
		{name: "the same card in another slot", value: resUUID0, nvidia: []string{resNV1}, inventory: []PCIDisplay{nv1, amd0},
			uuids: map[string]string{uuidKey(resUUID0): resNV1}, amd: []string{resAMD0}, reserved: []string{resNV1}},
		{name: "by address", value: "pci:" + resNV0, nvidia: []string{resNV0}, inventory: []PCIDisplay{nv0, amd0},
			amd: []string{resAMD0}, reserved: []string{resNV0}},
		{name: "an AMD card too", value: resUUID0 + ",pci:" + resAMD0, nvidia: []string{resNV0}, inventory: []PCIDisplay{nv0, amd0, amd1},
			uuids: two, amd: []string{resAMD1}, reserved: []string{resNV0, resAMD0}},
		{name: "one of two NVIDIA cards", value: resUUID0, nvidia: []string{resNV0, resNV1}, inventory: []PCIDisplay{nv0, nv1, amd0},
			uuids: two, left: []int{1}, reserved: []string{resNV0}},
		{name: "both NVIDIA cards", value: resUUID0 + "," + resUUID1, nvidia: []string{resNV0, resNV1}, inventory: []PCIDisplay{nv0, nv1, amd0},
			uuids: two, amd: []string{resAMD0}, reserved: []string{resNV0, resNV1}},
		{name: "only an AMD card", value: "pci:" + resAMD0, nvidia: []string{resNV0}, inventory: []PCIDisplay{nv0, amd0},
			left: []int{0}, reserved: []string{resAMD0}},
		{name: "an integrated GPU of another vendor", value: "pci:0000:00:02.0", nvidia: []string{resNV0, resNV1},
			inventory: []PCIDisplay{resCard("intel", "0000:00:02.0", "i915"), nv0, nv1, amd0}, left: []int{0, 1}, reserved: []string{"0000:00:02.0"}},
		{name: "nothing left", value: resUUID0, nvidia: []string{resNV0}, inventory: []PCIDisplay{nv0},
			uuids: two, none: true, reserved: []string{resNV0}},
		{name: "an AMD card without amdgpu is not left", value: resUUID0, nvidia: []string{resNV0}, inventory: []PCIDisplay{nv0, resCard("amd", resAMD0, "vfio-pci")},
			uuids: two, none: true, reserved: []string{resNV0}},
		// No answer from nvidia-smi, or another card: never use the NVIDIA card.
		{name: "nvidia-smi fails", value: resUUID0, inventory: []PCIDisplay{nv0, amd0},
			amd: []string{resAMD0}, reserved: []string{resNV0}, note: "counts as reserved"},
		{name: "nvidia-smi hangs", value: resUUID0, unknown: "nvidia-smi did not answer", inventory: []PCIDisplay{nv0, amd0}, uuids: two,
			amd: []string{resAMD0}, reserved: []string{resNV0}, note: "counts as reserved"},
		{name: "UUIDs cannot be read", value: resUUID0, nvidia: []string{resNV0}, inventory: []PCIDisplay{nv0, amd0},
			amd: []string{resAMD0}, reserved: []string{resNV0}, note: "counts as reserved"},
		{name: "another NVIDIA card", value: resUUID0, nvidia: []string{resNV1}, inventory: []PCIDisplay{nv1, amd0},
			uuids: map[string]string{uuidKey(resUUID1): resNV1}, amd: []string{resAMD0}, reserved: []string{resNV1}, note: "counts as reserved"},
		{name: "one of two is found, the other cannot be", value: resUUID0 + "," + resUUID1, nvidia: []string{resNV0}, inventory: []PCIDisplay{nv0, nv1, amd0},
			uuids: map[string]string{uuidKey(resUUID0): resNV0}, amd: []string{resAMD0}, reserved: []string{resNV0, resNV1}, note: resNV1},
		{name: "an address with nothing on it", value: "pci:" + resNV1, nvidia: []string{resNV0}, inventory: []PCIDisplay{nv0, amd0},
			amd: []string{resAMD0}, reserved: []string{resNV0}, note: "counts as reserved"},
		// The card is gone.
		{name: "gone, AMD cards left", value: resUUID0, inventory: []PCIDisplay{bmc, amd0},
			amd: []string{resAMD0}, note: "is not in this machine"},
		{name: "gone, nothing left", value: resUUID0, inventory: []PCIDisplay{bmc}, note: "is not in this machine"},
		{name: "an NVIDIA card nvidia-smi does not report", value: resUUID0, nvidia: []string{resNV0}, inventory: []PCIDisplay{nv0, nv1, amd0},
			uuids: two, amd: []string{resAMD0}, reserved: []string{resNV0}, note: "nvidia-smi does not report it"},
	} {
		caps, inv := reservedFixture(c.nvidia, c.inventory...)
		caps.GPUStateUnknown = c.unknown
		free, err := ReserveGPUs(c.value, caps, CardReaders{
			Inventory: func() []PCIDisplay { return inv },
			UUIDs: func() (map[string]string, error) {
				if c.unknown != "" || len(c.nvidia)+len(c.inventory) == 0 {
					t.Errorf("%s: read UUIDs", c.name)
				}
				if c.uuids == nil {
					return nil, errors.New("nvidia-smi failed")
				}
				return c.uuids, nil
			},
		})
		if err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		var amd []string
		for _, d := range free.AMD {
			amd = append(amd, d.Address)
		}
		if !reflect.DeepEqual(amd, c.amd) || !reflect.DeepEqual(free.NVIDIA, c.left) || free.None != c.none || !reflect.DeepEqual(free.Reserved, c.reserved) {
			t.Errorf("%s: AMD %v, NVIDIA %v, none %v, reserved %v", c.name, amd, free.NVIDIA, free.None, free.Reserved)
		}
		if (c.note == "") != (len(free.Notes) == 0) || !strings.Contains(strings.Join(free.Notes, "\n"), c.note) || len(free.Notes) > 1 {
			t.Errorf("%s: notes %q, want one with %q", c.name, free.Notes, c.note)
		}
		if free.Changes() != (len(c.amd) > 0 || len(c.left) > 0 || c.none) {
			t.Errorf("%s: Changes() = %v", c.name, free.Changes())
		}
	}

	// Unset: nothing is read. Malformed: an error, never "nothing reserved".
	caps, _ := reservedFixture([]string{resNV0})
	never := CardReaders{
		Inventory: func() []PCIDisplay { t.Error("read the inventory"); return nil },
		UUIDs:     func() (map[string]string, error) { t.Error("read UUIDs"); return nil, nil },
	}
	if free, err := ReserveGPUs(" ", caps, never); err != nil || !reflect.DeepEqual(free, FreeGPUs{}) {
		t.Errorf("unset: %+v, %v", free, err)
	}
	if _, err := ReserveGPUs("0", caps, never); err == nil || !strings.Contains(err.Error(), "RESERVED_GPUS") {
		t.Errorf("malformed: %v", err)
	}
}

// Beside keeps the indexes of AMD cards above the NVIDIA cards' when
// nvidia-smi reports none, and View is the sizing view of the free cards.
// A card is only gone when something says which cards are there: detected GPUs
// without an address and without an inventory could be the reserved one.
func TestReserveGPUsNeedsToKnowTheCards(t *testing.T) {
	unnamed := []GPU{{Index: 0, Name: "NVIDIA Test"}} // as vulkaninfo lists it
	amd0 := resCard("amd", resAMD0, "amdgpu")
	for _, c := range []struct {
		name      string
		value     string
		gpus      []GPU
		inventory []PCIDisplay
		refused   bool
	}{
		{"no inventory, a GPU without an address", resUUID0, unnamed, nil, true},
		{"the same by address", "pci:" + resNV0, unnamed, nil, true},
		{"beside a card nvidia-smi reports", resUUID0, append([]GPU{{Index: 1, PCIBusID: resNV1}}, unnamed...), nil, true},
		{"an inventory without the card", resUUID0, unnamed, []PCIDisplay{amd0}, false},
		{"no GPU at all", resUUID0, nil, nil, false},
		{"nvidia-smi names the cards", resUUID0, []GPU{{Index: 0, PCIBusID: resNV0}, {Index: 1, PCIBusID: resNV1}}, nil, false},
		{"nothing reserved", "", unnamed, nil, false},
	} {
		free, err := ReserveGPUs(c.value, &Capabilities{GPUs: c.gpus}, CardReaders{
			Inventory: func() []PCIDisplay { return c.inventory },
			UUIDs:     func() (map[string]string, error) { return map[string]string{uuidKey(resUUID0): resNV0}, nil },
		})
		if (err != nil) != c.refused || (c.refused && (!strings.Contains(err.Error(), "--gpus") || !strings.Contains(err.Error(), "could be it") || free.Changes())) {
			t.Errorf("%s: %+v, %v", c.name, free, err)
		}
	}
}

func TestFreeGPUsViews(t *testing.T) {
	nv0 := resCard("nvidia", resNV0, "nvidia")
	amd0, asleep := resCard("amd", resAMD0, "amdgpu"), resCard("amd", resAMD1, "amdgpu")
	asleep.VRAMTotalMB = 0
	reserve := func(caps *Capabilities, value string, inv ...PCIDisplay) FreeGPUs {
		t.Helper()
		free, err := ReserveGPUs(value, caps, CardReaders{Inventory: func() []PCIDisplay { return inv }})
		if err != nil {
			t.Fatal(err)
		}
		return free
	}

	caps, _ := reservedFixture([]string{resNV0})
	free := reserve(caps, "pci:"+resNV0, nv0, amd0, asleep)
	if got := free.Beside(caps); !reflect.DeepEqual(got.GPUs, caps.GPUs) {
		t.Errorf("beside the reported card: %+v", got.GPUs)
	}
	view := free.View(caps, "/opt/amd/llama-server")
	want := []GPU{{Index: 0, Name: "amd card", VRAMTotalMB: 32752, VRAMUsedMB: 10, Driver: "amdgpu", PCIBusID: resAMD0, PCIGen: 3, PCILanes: 8, BandwidthMBps: 7880, BandwidthSource: "sysfs_link"}}
	if !reflect.DeepEqual(view.GPUs, want) || view.AMDDefault == nil || view.AMDDefault.Server != "/opt/amd/llama-server" {
		t.Errorf("view %+v, %+v", view.GPUs, view.AMDDefault)
	}
	if len(caps.GPUs) != 1 || caps.AMDDefault != nil {
		t.Errorf("the detected capabilities were changed: %+v", caps)
	}

	// nvidia-smi reports nothing: detection found the AMD card through
	// vulkaninfo, without an address, as GPU 0.
	broken := &Capabilities{GPUs: []GPU{{Index: 0, Name: "AMD (RADV)", VRAMTotalMB: 32752}}, GPUStateUnknown: "nvidia-smi did not answer"}
	free = reserve(broken, resUUID0, nv0, amd0)
	got := free.Beside(broken)
	if len(got.GPUs) != 1 || got.GPUs[0].Index != 0 || got.GPUs[0].PCIBusID != resNV0 || got.GPUs[0].VRAMTotalMB != 0 || got.GPUStateUnknown != "" {
		t.Errorf("beside a card nvidia-smi does not report: %+v, %q", got.GPUs, got.GPUStateUnknown)
	}
	if broken.GPUs[0].Name != "AMD (RADV)" || broken.GPUStateUnknown == "" {
		t.Errorf("the detected capabilities were changed: %+v", broken)
	}

	both, _ := reservedFixture([]string{resNV0, resNV1})
	free = reserve(both, "pci:"+resNV0, nv0, resCard("nvidia", resNV1, "nvidia"), amd0)
	if view := free.View(both, "x"); len(view.GPUs) != 1 || view.GPUs[0].Index != 1 || view.AMDDefault != nil {
		t.Errorf("view of the other NVIDIA card: %+v", view)
	}
	free = reserve(caps, "pci:"+resNV0, nv0)
	if view := free.View(caps, "x"); len(view.GPUs) != 0 || view.AMDDefault != nil {
		t.Errorf("view without a card: %+v", view)
	}
	if view := (FreeGPUs{}).View(caps, "x"); view != caps {
		t.Error("an unchanged card set was copied")
	}
}

func TestNVIDIAUUIDs(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("shell fixture")
	}
	bin := t.TempDir()
	write := func(script string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(bin, "nvidia-smi"), []byte("#!/bin/sh\n"+script), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("PATH", bin)
	write("echo '00000000:0A:00.0, " + resUUID1 + "'\necho 'no card'\n")
	got, err := NVIDIAUUIDs()
	if want := map[string]string{"aaaaaaaabbbbccccddddeeeeeeeeeeee": resNV0}; err != nil || !reflect.DeepEqual(got, want) {
		t.Errorf("got %v, %v", got, err)
	}
	write("exit 9\n")
	if got, err := NVIDIAUUIDs(); err == nil {
		t.Errorf("a failing nvidia-smi: %v", got)
	}
}

func TestEnableAMDIsProcessOnly(t *testing.T) {
	t.Setenv("GGRUN_EXPERIMENTAL_AMD", "")
	t.Setenv(MixedVendorEnv, "")
	undo := EnableAMD()
	if ExperimentalAMD() != (runtime.GOOS == "linux") || os.Getenv("GGRUN_EXPERIMENTAL_AMD") != "" {
		t.Errorf("on: %v, environment %q", ExperimentalAMD(), os.Getenv("GGRUN_EXPERIMENTAL_AMD"))
	}
	undo()
	if ExperimentalAMD() {
		t.Error("the undo left it on")
	}
}
