package cli

import (
	"fmt"
	"os"
	"strings"

	"devai/internals/config"
)

func Search() {

	if len(os.Args) < 3 {
		fmt.Println("Usage: devctl search <keyword>")
		return
	}

	keyword := strings.ToLower(os.Args[2])

	cfg, err := config.LoadCommands()
	if err != nil {
		fmt.Println("Error loading config:", err)
		return
	}

	fmt.Println("Found commands:\n")

	found := false

	for name, cmd := range cfg.Commands {

		if strings.Contains(strings.ToLower(name), keyword) ||
			strings.Contains(strings.ToLower(cmd.Description), keyword) {

			fmt.Println("-", name)
			fmt.Println("  Description:", cmd.Description)
			fmt.Println()

			found = true
		}
	}

	if !found {
		fmt.Println("No matching commands found")
	}
}