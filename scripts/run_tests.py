#!/usr/bin/env python3
"""
Comprehensive test runner for Movie Sentiment Analysis

Runs all tests including unit, integration, load, and security tests.
"""

import os
import sys
import subprocess
import argparse
import json
import time
from pathlib import Path
from typing import List, Dict, Any

# Add backend to path
sys.path.append(str(Path(__file__).parent.parent / "backend"))

class TestRunner:
    """Comprehensive test runner."""
    
    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.results = {}
        self.start_time = time.time()
    
    def run_command(self, command: List[str], cwd: str = None) -> Dict[str, Any]:
        """Run a command and return results."""
        try:
            result = subprocess.run(
                command,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=300  # 5 minute timeout
            )
            
            return {
                "success": result.returncode == 0,
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "command": " ".join(command)
            }
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "returncode": -1,
                "stdout": "",
                "stderr": "Command timed out after 5 minutes",
                "command": " ".join(command)
            }
        except Exception as e:
            return {
                "success": False,
                "returncode": -1,
                "stdout": "",
                "stderr": str(e),
                "command": " ".join(command)
            }
    
    def run_unit_tests(self) -> bool:
        """Run unit tests."""
        print("🧪 Running unit tests...")
        
        # Run pytest with coverage
        command = [
            "python", "-m", "pytest",
            "tests/",
            "-v",
            "--cov=backend",
            "--cov-report=html:htmlcov",
            "--cov-report=json:coverage.json",
            "--cov-report=term-missing",
            "--junitxml=test-results.xml"
        ]
        
        result = self.run_command(command)
        self.results["unit_tests"] = result
        
        if result["success"]:
            print("✅ Unit tests passed")
        else:
            print("❌ Unit tests failed")
            if self.verbose:
                print(f"Error: {result['stderr']}")
        
        return result["success"]
    
    def run_integration_tests(self) -> bool:
        """Run integration tests."""
        print("🔗 Running integration tests...")
        
        # Start services for integration tests
        self.start_services()
        
        try:
            # Run integration tests
            command = [
                "python", "-m", "pytest",
                "tests/test_integration.py",
                "-v",
                "--timeout=60"
            ]
            
            result = self.run_command(command)
            self.results["integration_tests"] = result
            
            if result["success"]:
                print("✅ Integration tests passed")
            else:
                print("❌ Integration tests failed")
                if self.verbose:
                    print(f"Error: {result['stderr']}")
            
            return result["success"]
        finally:
            self.stop_services()
    
    def run_load_tests(self) -> bool:
        """Run load tests with k6."""
        print("⚡ Running load tests...")
        
        # Check if k6 is installed
        k6_check = self.run_command(["k6", "version"])
        if not k6_check["success"]:
            print("❌ k6 not found. Please install k6 to run load tests.")
            return False
        
        # Start services
        self.start_services()
        
        try:
            # Run load tests
            command = [
                "k6", "run",
                "--out", "json=load-test-results.json",
                "k6/load_test.js"
            ]
            
            result = self.run_command(command)
            self.results["load_tests"] = result
            
            if result["success"]:
                print("✅ Load tests passed")
            else:
                print("❌ Load tests failed")
                if self.verbose:
                    print(f"Error: {result['stderr']}")
            
            return result["success"]
        finally:
            self.stop_services()
    
    def run_security_tests(self) -> bool:
        """Run security tests."""
        print("🔒 Running security tests...")
        
        security_results = {}
        
        # Bandit security linter
        print("  Running Bandit security linter...")
        bandit_result = self.run_command([
            "python", "-m", "bandit",
            "-r", "backend/",
            "-f", "json",
            "-o", "bandit-report.json"
        ])
        security_results["bandit"] = bandit_result
        
        # Safety dependency check
        print("  Running Safety dependency check...")
        safety_result = self.run_command([
            "python", "-m", "safety",
            "check",
            "--json",
            "--output", "safety-report.json"
        ])
        security_results["safety"] = safety_result
        
        # pip-audit
        print("  Running pip-audit...")
        pip_audit_result = self.run_command([
            "python", "-m", "pip_audit",
            "--format=json",
            "--output=pip-audit-report.json"
        ])
        security_results["pip_audit"] = pip_audit_result
        
        self.results["security_tests"] = security_results
        
        # Check if any security tests failed
        failed = any(not result["success"] for result in security_results.values())
        
        if not failed:
            print("✅ Security tests passed")
        else:
            print("❌ Security tests failed")
            if self.verbose:
                for name, result in security_results.items():
                    if not result["success"]:
                        print(f"  {name}: {result['stderr']}")
        
        return not failed
    
    def run_lint_tests(self) -> bool:
        """Run linting tests."""
        print("🔍 Running linting tests...")
        
        lint_results = {}
        
        # Black formatting check
        print("  Running Black formatting check...")
        black_result = self.run_command([
            "python", "-m", "black",
            "--check",
            "--diff",
            "backend/"
        ])
        lint_results["black"] = black_result
        
        # Flake8 linting
        print("  Running Flake8 linting...")
        flake8_result = self.run_command([
            "python", "-m", "flake8",
            "backend/",
            "--max-line-length=88",
            "--extend-ignore=E203,W503"
        ])
        lint_results["flake8"] = flake8_result
        
        # isort import sorting
        print("  Running isort import sorting check...")
        isort_result = self.run_command([
            "python", "-m", "isort",
            "--check-only",
            "--diff",
            "backend/"
        ])
        lint_results["isort"] = isort_result
        
        # MyPy type checking
        print("  Running MyPy type checking...")
        mypy_result = self.run_command([
            "python", "-m", "mypy",
            "backend/",
            "--ignore-missing-imports"
        ])
        lint_results["mypy"] = mypy_result
        
        self.results["lint_tests"] = lint_results
        
        # Check if any lint tests failed
        failed = any(not result["success"] for result in lint_results.values())
        
        if not failed:
            print("✅ Lint tests passed")
        else:
            print("❌ Lint tests failed")
            if self.verbose:
                for name, result in lint_results.items():
                    if not result["success"]:
                        print(f"  {name}: {result['stderr']}")
        
        return not failed
    
    def run_model_tests(self) -> bool:
        """Run model-specific tests."""
        print("🤖 Running model tests...")
        
        # Test model training
        print("  Testing model training...")
        train_result = self.run_command([
            "python", "backend/model/train_distilbert.py",
            "--datasets", "imdb",
            "--max-samples", "100",
            "--output", "test_model"
        ])
        
        # Test model export
        if train_result["success"]:
            print("  Testing model export...")
            export_result = self.run_command([
                "python", "backend/model/export_onnx.py",
                "--model-path", "test_model",
                "--output-path", "test_model.onnx"
            ])
        else:
            export_result = {"success": False, "stderr": "Training failed"}
        
        # Test model inference
        if export_result["success"]:
            print("  Testing model inference...")
            inference_result = self.run_command([
                "python", "backend/model/serve.py",
                "--model-type", "onnx",
                "--model-path", "test_model.onnx",
                "--text", "This movie was amazing!"
            ])
        else:
            inference_result = {"success": False, "stderr": "Export failed"}
        
        self.results["model_tests"] = {
            "training": train_result,
            "export": export_result,
            "inference": inference_result
        }
        
        # Clean up test files
        import shutil
        for path in ["test_model", "test_model.onnx"]:
            if os.path.exists(path):
                shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)
        
        success = all(result["success"] for result in self.results["model_tests"].values())
        
        if success:
            print("✅ Model tests passed")
        else:
            print("❌ Model tests failed")
            if self.verbose:
                for name, result in self.results["model_tests"].items():
                    if not result["success"]:
                        print(f"  {name}: {result['stderr']}")
        
        return success
    
    def start_services(self):
        """Start required services for testing."""
        print("🚀 Starting services...")
        
        # Start Redis
        redis_result = self.run_command(["redis-server", "--daemonize", "yes"])
        if not redis_result["success"]:
            print("Warning: Could not start Redis")
        
        # Start Celery worker
        self.celery_process = subprocess.Popen([
            "celery", "-A", "backend.tasks", "worker",
            "--loglevel=info",
            "--concurrency=1"
        ])
        
        # Wait for services to start
        time.sleep(5)
    
    def stop_services(self):
        """Stop services."""
        print("🛑 Stopping services...")
        
        # Stop Celery worker
        if hasattr(self, 'celery_process'):
            self.celery_process.terminate()
            self.celery_process.wait()
        
        # Stop Redis
        self.run_command(["redis-cli", "shutdown"])
    
    def generate_report(self):
        """Generate test report."""
        print("\n📊 Generating test report...")
        
        total_time = time.time() - self.start_time
        
        report = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_time": total_time,
            "results": self.results,
            "summary": {
                "unit_tests": self.results.get("unit_tests", {}).get("success", False),
                "integration_tests": self.results.get("integration_tests", {}).get("success", False),
                "load_tests": self.results.get("load_tests", {}).get("success", False),
                "security_tests": self.results.get("security_tests", {}),
                "lint_tests": self.results.get("lint_tests", {}),
                "model_tests": self.results.get("model_tests", {}),
            }
        }
        
        # Save report
        with open("test-report.json", "w") as f:
            json.dump(report, f, indent=2)
        
        # Print summary
        print("\n" + "="*50)
        print("TEST SUMMARY")
        print("="*50)
        print(f"Total time: {total_time:.2f} seconds")
        print(f"Unit tests: {'✅ PASS' if report['summary']['unit_tests'] else '❌ FAIL'}")
        print(f"Integration tests: {'✅ PASS' if report['summary']['integration_tests'] else '❌ FAIL'}")
        print(f"Load tests: {'✅ PASS' if report['summary']['load_tests'] else '❌ FAIL'}")
        print(f"Security tests: {'✅ PASS' if all(r.get('success', False) for r in report['summary']['security_tests'].values()) else '❌ FAIL'}")
        print(f"Lint tests: {'✅ PASS' if all(r.get('success', False) for r in report['summary']['lint_tests'].values()) else '❌ FAIL'}")
        print(f"Model tests: {'✅ PASS' if all(r.get('success', False) for r in report['summary']['model_tests'].values()) else '❌ FAIL'}")
        print("="*50)
        
        return report

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Run comprehensive tests")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--unit", action="store_true", help="Run only unit tests")
    parser.add_argument("--integration", action="store_true", help="Run only integration tests")
    parser.add_argument("--load", action="store_true", help="Run only load tests")
    parser.add_argument("--security", action="store_true", help="Run only security tests")
    parser.add_argument("--lint", action="store_true", help="Run only lint tests")
    parser.add_argument("--model", action="store_true", help="Run only model tests")
    parser.add_argument("--all", action="store_true", help="Run all tests (default)")
    
    args = parser.parse_args()
    
    # Default to all tests if no specific test type is specified
    if not any([args.unit, args.integration, args.load, args.security, args.lint, args.model]):
        args.all = True
    
    runner = TestRunner(verbose=args.verbose)
    
    print("🧪 Starting comprehensive test suite...")
    print(f"Verbose mode: {'ON' if args.verbose else 'OFF'}")
    print()
    
    success = True
    
    try:
        if args.unit or args.all:
            success &= runner.run_unit_tests()
        
        if args.integration or args.all:
            success &= runner.run_integration_tests()
        
        if args.load or args.all:
            success &= runner.run_load_tests()
        
        if args.security or args.all:
            success &= runner.run_security_tests()
        
        if args.lint or args.all:
            success &= runner.run_lint_tests()
        
        if args.model or args.all:
            success &= runner.run_model_tests()
        
    except KeyboardInterrupt:
        print("\n⚠️ Tests interrupted by user")
        success = False
    except Exception as e:
        print(f"\n❌ Test runner error: {e}")
        success = False
    finally:
        # Generate report
        runner.generate_report()
        
        if success:
            print("\n🎉 All tests completed successfully!")
            sys.exit(0)
        else:
            print("\n💥 Some tests failed!")
            sys.exit(1)

if __name__ == "__main__":
    main()
