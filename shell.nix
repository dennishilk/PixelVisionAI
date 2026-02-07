{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
  buildInputs = [
    pkgs.python311Full
    pkgs.python311Packages.pyyaml
    pkgs.python311Packages.numpy
    pkgs.python311Packages.mss
    pkgs.python311Packages.opencv4
    pkgs.python311Packages.pillow
    pkgs.python311Packages.pyautogui
    pkgs.python311Packages.pynput
  ];

  shellHook = ''
    echo "PixelVisionAI dev shell ready"
  '';
}
