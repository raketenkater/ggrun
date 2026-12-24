package config

import (
	"go/ast"
	"go/parser"
	"go/token"
	"slices"
	"strconv"
	"testing"
)

// A key with a field in Config has a case in setConfigValue and in value, and
// belongs to an option. A case without an option would be read from the file
// but shown nowhere.
func TestConfigKeysAreOptions(t *testing.T) {
	file, err := parser.ParseFile(token.NewFileSet(), "config.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	cases := map[string][]string{}
	for _, d := range file.Decls {
		fn, ok := d.(*ast.FuncDecl)
		if !ok || (fn.Name.Name != "setConfigValue" && fn.Name.Name != "value") {
			continue
		}
		for _, st := range fn.Body.List {
			sw, ok := st.(*ast.SwitchStmt)
			if !ok {
				continue
			}
			for _, clause := range sw.Body.List {
				for _, e := range clause.(*ast.CaseClause).List {
					key, _ := strconv.Unquote(e.(*ast.BasicLit).Value)
					cases[fn.Name.Name] = append(cases[fn.Name.Name], key)
					if _, ok := optionByKey(key); !ok {
						t.Errorf("%s reads %s, which is no option", fn.Name.Name, key)
					}
				}
			}
		}
	}
	set, shown := cases["setConfigValue"], cases["value"]
	slices.Sort(set)
	slices.Sort(shown)
	if len(set) == 0 || !slices.Equal(set, shown) {
		t.Errorf("setConfigValue and value know different keys:\n%v\n%v", set, shown)
	}
}
