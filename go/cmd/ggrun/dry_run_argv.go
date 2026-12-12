package main

import "github.com/raketenkater/ggrun/pkg/placement"

// argvMemoryLines describes each card under the server argv when a placement
// override makes that argv differ from the planner's base plan.
func argvMemoryLines(label string, req *launchRequest, s *placement.Strategy, model *placement.ModelProfile, argv []string, device func(int) string) []string {
	return nil
}

// plannerReserveLines shows what the planner held back on each card beyond
// the table's graph/runtime column.
func plannerReserveLines(label string, s *placement.Strategy, device func(int) string) []string {
	return nil
}
