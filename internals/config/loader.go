package config

import (
  "encoding/json"
  "os"
)

type Command struct {
  Description string `json:"description"`
  Command     string `json:"command"`
}

type Config struct {
  Commands map[string]Command `json:"commands"`
}

func LoadCommands() (Config, error) {

  file, err := os.ReadFile("commands.json")
  if err != nil {
    return Config{}, err
  }

  var config Config

  err = json.Unmarshal(file, &config)
  if err != nil {
    return Config{}, err
  }

  return config, nil
}