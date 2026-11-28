package placement

import "testing"

// Invariant 9: performance evidence measured under one power profile is never
// found under the other, and a key without a profile hashes as before.
func TestCalibrationScopeKeyPowerProfileAppendedOnlyWhenSet(t *testing.T) {
	base := CalibrationScopeKey{ModelIdentity: "m", BackendIdentity: "b", HardwareID: "h", WorkloadProfile: "parallel", AdmissionRows: "noncuda-v1"}
	held := base
	held.PowerProfile = "compute:0000:0c:00.0"
	if held.String() == base.String() {
		t.Fatal("a COMPUTE launch must not find default-profile evidence")
	}
	other := base
	other.PowerProfile = "compute:0000:0d:00.0"
	if other.String() == held.String() {
		t.Fatal("COMPUTE on other cards must differ")
	}
	again := base
	again.PowerProfile = ""
	if again.String() != base.String() {
		t.Fatal("an empty component changed the key")
	}
}
