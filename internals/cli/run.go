package cli

import (
	"fmt"
	"os"

	"devai/internals/config"
	"devai/internals/executor"
)

func Run() {

	if len(os.Args) < 3 {
		fmt.Println("Usage: devctl run <command>")
		return
	}

	name := os.Args[2]

	// Load commands
	cfg, err := config.LoadCommands()
	if err != nil {
		fmt.Println("Error loading config:", err)
		return
	}

	// Find command
	cmd, exists := cfg.Commands[name]
	if !exists {
		fmt.Println("Command not found")
		return
	}

	fmt.Println("Running:", name)

	// Execute command from JSON
	err = executor.Execute(cmd.Command)
	if err != nil {
		fmt.Println("Execution error:", err)
	}
}