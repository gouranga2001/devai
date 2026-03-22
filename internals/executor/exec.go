package executor

import (
	"os"
	"os/exec"
)

func Execute(command string) error {

	cmd := exec.Command("sh", "-c", command)

	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr

	return cmd.Run()
}