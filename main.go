package main

import (
	"fmt"
	"os"

	"devai/internals/cli"
)

func main() {

	if len(os.Args) < 2 {
		fmt.Println("Usage: devai <command>")
		return
	}

	action := os.Args[1]

	switch action {

	case "run":
		cli.Run()

	case "search":
		cli.Search()

	default:
		fmt.Println("Unknown command")
	}
}