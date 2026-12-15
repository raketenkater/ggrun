package main

import (
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"testing"
	"time"
)

func (f *fakeBackend) Kill() { _ = f.Stop() }
func (f *fakeBackend) LogSince(offset int) (string, int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if offset < 0 || offset > len(f.log) {
		offset = 0
	}
	return f.log[offset:], len(f.log)
}

var fastServingWatch = servingWatch{interval: 10 * time.Millisecond, probeTimeout: 50 * time.Millisecond, confirmAfter: 150 * time.Millisecond}

func answeringHealth(t *testing.T) string {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(http.StatusOK) }))
	t.Cleanup(srv.Close)
	return srv.URL + "/health"
}

func waitServing(t *testing.T, b servingBackend, sig chan os.Signal, url string, within time.Duration) (crashed, returned bool) {
	t.Helper()
	done := make(chan bool, 1)
	go func() { done <- waitForShutdownCrashOrWedge(b, sig, url, fastServingWatch) }()
	select {
	case c := <-done:
		return c, true
	case <-time.After(within):
		return false, false
	}
}

const ikCublasAbort = "CUDA error: an unsupported value or parameter was passed to the function\n" +
	"  current device: 0, in function ggml_cuda_op_mul_mat_cublas at /src/ggml/src/ggml-cuda.cu:1878\n" +
	"/src/ggml/src/ggml-cuda.cu:139: CUDA error\n"

// The B2 acceptance cell: ik aborted on a cuBLAS error, its backtrace helper
// deadlocked, and the process lived on answering nothing. Serving must end.
func TestServingWatchStopsABackendHungAfterAFatalError(t *testing.T) {
	b := newFakeBackend()
	b.appendLog("srv  update_slots: all slots are idle\n")
	sig := make(chan os.Signal, 1)
	url := silentHealth(t)
	go func() { time.Sleep(50 * time.Millisecond); b.appendLog(ikCublasAbort) }()
	crashed, returned := waitServing(t, b, sig, url, 5*time.Second)
	if !returned || !crashed {
		t.Fatalf("hung backend after a fatal error must end serving as a crash (returned=%v crashed=%v)", returned, crashed)
	}
	if b.IsRunning() {
		t.Fatal("the hung backend must be killed")
	}
}

// The serving watch samples a failed backend as soon as it sees the fatal
// line, while the process still holds its memory, and only then.
func TestServingWatchSamplesAFailedBackendWhileItRuns(t *testing.T) {
	b := newFakeBackend()
	b.appendLog("srv  update_slots: all slots are idle\n")
	var mu sync.Mutex
	var calls int
	var runningAtSample bool
	w := fastServingWatch
	w.onFatal = func() { mu.Lock(); calls++; runningAtSample = b.IsRunning(); mu.Unlock() }
	done := make(chan bool, 1)
	go func() { done <- waitForShutdownCrashOrWedge(b, make(chan os.Signal, 1), silentHealth(t), w) }()
	time.Sleep(50 * time.Millisecond)
	mu.Lock()
	if calls != 0 {
		t.Fatalf("sampled %d time(s) before any fatal line", calls)
	}
	mu.Unlock()
	b.appendLog(ikCublasAbort)
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("the hung backend was not stopped")
	}
	mu.Lock()
	defer mu.Unlock()
	if calls != 1 || !runningAtSample {
		t.Fatalf("failure sample: calls=%d runningAtSample=%v, want one sample of the live backend", calls, runningAtSample)
	}
}

// Mainline prefixes its own log lines; ggml's abort line carries a source location.
func TestServingFatalLineFormats(t *testing.T) {
	for _, line := range []string{
		"CUDA error: out of memory",
		"0.12.345.678 E CUDA error: an illegal memory access was encountered",
		"/src/ggml/src/ggml-cuda.cu:139: CUDA error",
		"/src/ggml/src/ggml.c:5432: GGML_ASSERT(ne0 > 0) failed",
		"terminate called after throwing an instance of 'std::runtime_error'",
		"/__w/ggrun/ggrun/.ik_llama.cpp/ggml/src/ggml-cuda/mmq.cuh:112: fatal error",
	} {
		if servingFatalLine("ok\n"+line+"\n") == "" {
			t.Fatalf("fatal line not recognized: %q", line)
		}
	}
	for _, line := range []string{
		`VERB [ log_server_request] request | request="{\"messages\":[{\"content\":\"CUDA error: out of memory\"}]}"`,
		"The build failed with: CUDA error: out of memory",
		"INFO [ print] the user mentions a Segmentation fault",
	} {
		if got := servingFatalLine(line + "\n"); got != "" {
			t.Fatalf("text in a logged prompt or answer counted as fatal: %q", got)
		}
	}
}

// A fatal-looking line on its own line in generated text, while the server
// keeps answering, must never stop it.
func TestServingWatchKeepsAnAnsweringServer(t *testing.T) {
	b := newFakeBackend()
	b.appendLog("CUDA error: out of memory\n")
	sig := make(chan os.Signal, 1)
	if _, returned := waitServing(t, b, sig, answeringHealth(t), 600*time.Millisecond); returned {
		t.Fatal("a server that still answers /health was treated as dead")
	}
	if !b.IsRunning() {
		t.Fatal("an answering server was killed")
	}
}

// A silent /health with CPU still advancing is a long decode, not a hang.
func TestServingWatchKeepsABusyServer(t *testing.T) {
	b := newFakeBackend()
	b.burning = true
	b.appendLog("CUDA error: out of memory\n")
	sig := make(chan os.Signal, 1)
	if _, returned := waitServing(t, b, sig, silentHealth(t), 600*time.Millisecond); returned {
		t.Fatal("a backend still using CPU was treated as hung")
	}
}

func TestServingWatchStillHonoursShutdownAndExit(t *testing.T) {
	b := newFakeBackend()
	sig := make(chan os.Signal, 1)
	sig <- os.Interrupt
	if crashed, returned := waitServing(t, b, sig, answeringHealth(t), 2*time.Second); !returned || crashed {
		t.Fatal("a shutdown signal must end serving as a clean stop")
	}
	b2 := newFakeBackend()
	_ = b2.Stop()
	if crashed, returned := waitServing(t, b2, make(chan os.Signal, 1), answeringHealth(t), 2*time.Second); !returned || !crashed {
		t.Fatal("an exited backend must end serving as a crash")
	}
}

// A backend that prints a fatal line and then answers /health again survived
// it. The sample taken for that line must be dropped, or a later failure the
// backend dies of between ticks would be judged by a stale reading.
func TestServingWatchDropsTheSampleOfASurvivedFailure(t *testing.T) {
	b := newFakeBackend()
	b.appendLog("srv  update_slots: all slots are idle\n")
	var mu sync.Mutex
	sampled := false
	w := fastServingWatch
	w.onFatal = func() { mu.Lock(); sampled = true; mu.Unlock() }
	w.onRecover = func() { mu.Lock(); sampled = false; mu.Unlock() }
	done := make(chan bool, 1)
	go func() { done <- waitForShutdownCrashOrWedge(b, make(chan os.Signal, 1), answeringHealth(t), w) }()
	b.appendLog(ikCublasAbort)
	time.Sleep(100 * time.Millisecond)
	// The backend now exits before the watch sees another fatal line.
	_ = b.Stop()
	select {
	case crashed := <-done:
		if !crashed {
			t.Fatal("an exited backend must end serving as a crash")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the exited backend was not noticed")
	}
	mu.Lock()
	defer mu.Unlock()
	if sampled {
		t.Fatal("the sample of a failure the backend survived was kept for its later exit")
	}
}

// The lines a Vulkan backend printed when a card was reset mid-request: the
// process kept running, but every later request failed and it aborted later.
const vulkanDeviceLost = "111.30.620.215 E ggml_vulkan: device lost on Vulkan3\n" +
	"111.30.624.807 E srv  update_slots: decode() failed: vk::Queue::submit: ErrorDeviceLost\n" +
	"111.30.624.814 E srv    send_error: task id = 12, error: decode() failed: vk::Queue::submit: ErrorDeviceLost\n"

func TestServingDeviceLostNamesTheDevice(t *testing.T) {
	cases := map[string]string{
		vulkanDeviceLost: "Vulkan3",
		"ggml_vulkan: device lost on Vulkan1 waiting for submission (nodes 12 to 40):\n": "Vulkan1",
		"srv  update_slots: all slots are idle\n":                                        "",
		// a prompt or answer quoting the line is logged after another prefix
		"0.12.345.678 I srv  log_server_r: request: {\"content\":\"ggml_vulkan: device lost on Vulkan0\"}\n": "",
		"0.12.345.678 D user wrote ggml_vulkan: device lost on Vulkan0\n":                                    "",
	}
	for text, want := range cases {
		if got := servingDeviceLost(text); got != want {
			t.Errorf("servingDeviceLost(%q) = %q, want %q", text, got, want)
		}
	}
}

// A lost device must end serving at once, although /health still answers: the
// server would only fail requests until a later check aborts it.
func TestServingWatchStopsABackendThatLostADevice(t *testing.T) {
	b := newFakeBackend()
	b.appendLog("srv  update_slots: all slots are idle\n")
	var mu sync.Mutex
	lost := ""
	w := fastServingWatch
	w.onDeviceLost = func(device string) { mu.Lock(); lost = device; mu.Unlock() }
	done := make(chan bool, 1)
	go func() { done <- waitForShutdownCrashOrWedge(b, make(chan os.Signal, 1), answeringHealth(t), w) }()
	time.Sleep(30 * time.Millisecond)
	b.appendLog(vulkanDeviceLost)
	select {
	case crashed := <-done:
		if !crashed {
			t.Fatal("a lost device must end serving as a crash")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the lost device was not noticed while /health answered")
	}
	if b.IsRunning() {
		t.Fatal("the backend with a lost device must be stopped")
	}
	mu.Lock()
	defer mu.Unlock()
	if lost != "Vulkan3" {
		t.Fatalf("onDeviceLost got %q, want Vulkan3", lost)
	}
}

// The restarts after a lost device are bounded: three are allowed, the fourth
// lost device ends the session.
func TestDeviceLostRestartsAreBounded(t *testing.T) {
	for done := 0; done < maxDeviceLostRestarts; done++ {
		if !deviceLostRestartAllowed(done) {
			t.Fatalf("restart after %d earlier restart(s) refused", done)
		}
	}
	if maxDeviceLostRestarts != 3 || deviceLostRestartAllowed(maxDeviceLostRestarts) || deviceLostRestartAllowed(maxDeviceLostRestarts+1) {
		t.Fatalf("restarts must stop after %d (max %d)", 3, maxDeviceLostRestarts)
	}
}

func TestDeviceLostNoReleaseMessageNamesTheLostDevice(t *testing.T) {
	msg := deviceLostNoReleaseMessage("Vulkan3", time.Minute)
	for _, want := range []string{"Vulkan3 was lost", "not released within 1m0s", "exiting", "dmesg"} {
		if !strings.Contains(msg, want) {
			t.Errorf("message %q lacks %q", msg, want)
		}
	}
	if strings.Contains(msg, "support expert") {
		t.Errorf("message %q names the advisor path", msg)
	}
}

func TestDeviceLostNoticeSaysWhatHappensNext(t *testing.T) {
	msg := deviceLostNotice("Vulkan3", 1, maxDeviceLostRestarts)
	for _, want := range []string{"Vulkan3", "restarts it with the same placement", "restart 1 of at most 3", "send it again"} {
		if !strings.Contains(msg, want) {
			t.Errorf("notice %q lacks %q", msg, want)
		}
	}
}
