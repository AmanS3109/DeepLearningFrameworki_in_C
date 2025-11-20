#!/bin/bash

# stop the script if any error occurs
set -xe

echo "Compiling..."

# echo "Compiling C executable..."
# gcc -Wall -Wextra -O2 nn.c -o nn_c

echo "Compiling C++ executable..."
g++ -Wall -Wextra -O2 nn.cpp -o nn_cpp

echo "Build Successful!"

