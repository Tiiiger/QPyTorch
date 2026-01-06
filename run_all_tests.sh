#!/bin/bash
# Script to run all QPyTorch tests with ROCm support
# Tests both CPU and GPU (CUDA/ROCm) functionality

set -e  # Exit on error

# Colors for output
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Setup log file
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOGFILE="test_results_${TIMESTAMP}.log"

# Function to log to both console and file
log() {
    echo -e "$@" | tee -a "$LOGFILE"
}

log "=========================================="
log "QPyTorch Test Suite (ROCm Fork)"
log "=========================================="
log "Log file: $LOGFILE"
log ""

# Check if PyTorch detects GPU
if python -c "import torch; print(torch.cuda.is_available())" | grep -q "True"; then
    log -e "${GREEN}✓${NC} GPU detected ($(python -c "import torch; print(torch.cuda.get_device_name(0))"))"
    GPU_AVAILABLE=true
else
    log -e "${YELLOW}!${NC} No GPU detected - will run CPU tests only"
    GPU_AVAILABLE=false
fi
log ""

# Array to track test results
declare -a PASSED_TESTS
declare -a FAILED_TESTS

# Function to run a single test
run_test() {
    local test_file=$1
    local test_name=$(basename "$test_file" .py)
    
    log "----------------------------------------"
    log "Running: $test_name"
    log "----------------------------------------"
    
    if python -m pytest "$test_file" -v 2>&1 | tee -a "$LOGFILE"; then
        log -e "${GREEN}✓ PASSED${NC}: $test_name"
        PASSED_TESTS+=("$test_name")
    else
        log -e "${RED}✗ FAILED${NC}: $test_name"
        FAILED_TESTS+=("$test_name")
        return 1
    fi
}

# Run all tests in the test directory
cd "$(dirname "$0")"

log "Starting test execution..."
log ""

for test_file in test/test_*.py; do
    if [ -f "$test_file" ]; then
        run_test "$test_file" || true  # Continue even if test fails
        log ""
    fi
done

# Summary
log "=========================================="
log "Test Summary"
log "=========================================="
log ""

if [ ${#PASSED_TESTS[@]} -gt 0 ]; then
    log -e "${GREEN}Passed Tests (${#PASSED_TESTS[@]}):${NC}"
    for test in "${PASSED_TESTS[@]}"; do
        log "  ✓ $test"
    done
    log ""
fi

if [ ${#FAILED_TESTS[@]} -gt 0 ]; then
    log -e "${RED}Failed Tests (${#FAILED_TESTS[@]}):${NC}"
    for test in "${FAILED_TESTS[@]}"; do
        log "  ✗ $test"
    done
    log ""
    log "Full log saved to: $LOGFILE"
    exit 1
else
    log -e "${GREEN}All tests passed!${NC}"
    log "Full log saved to: $LOGFILE"
    exit 0
fi
