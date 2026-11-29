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
	// Golden hashes computed on the base commit (626cb60), before the
	// component existed.
	gated := CalibrationScopeKey{ModelIdentity: "m", BackendIdentity: "b", HardwareID: "h", WorkloadProfile: "parallel", ContextSize: 4096, Parallel: 1, AdmissionRows: "noncuda-v1"}
	if got := gated.String(); got != "c1dc49bd0060c6e582cbf832c480cd06a67e493e46da4a2161c37c2e1876f2cf" {
		t.Fatalf("key without a profile changed: %s", got)
	}
	// The order of the appended parts, both set (pinned on this commit).
	both := gated
	both.PowerProfile = "compute:0000:0c:00.0"
	if got := both.String(); got != "6f11b085bbd1ecf39f2f9f11e472264523eb29b4ebe7258954e59cad94d9690b" {
		t.Fatalf("admission-rows + power-profile key changed: %s", got)
	}
	plain := CalibrationScopeKey{ModelIdentity: "m", BackendIdentity: "b", HardwareID: "h", WorkloadProfile: "parallel"}
	if got := plain.String(); got != "974bed4cd307de17cf968bed1c93a273158fda9cdf1534afe2dc24e2009ef7b6" {
		t.Fatalf("key without a profile changed: %s", got)
	}
}
