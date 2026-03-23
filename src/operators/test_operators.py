"""
Tests for operators module.

This module tests:
1. Import functionality of all operators
2. Compatibility with Evox framework
3. Correctness of operator implementations
4. Support for different data types (bool, int, float)
"""

import sys
import os
import unittest

# Add project root to path
PROJECT_ROOT = os.path.join(os.path.dirname(__file__), '../..')
PROJECT_ROOT = os.path.abspath(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))

import torch
from evox.core import Algorithm, Problem, Mutable
from evox import workflows

# Import operators
from operators import (
    # Selection
    crowding_distance,
    non_dominate_rank,
    # Mutation
    bitflip,
    Bitflip,
    # Crossover
    uniform_rand,
    UniformRand,
)
from operators.mutation import bitflip as mutation_bitflip
from operators.crossover import uniform_rand as crossover_uniform_rand


class DummyDiscreteProblem(Problem):
    """Simple discrete problem for testing."""
    
    def __init__(self, d: int = 10, m: int = 2):
        super().__init__()
        self.d = d
        self.m = m
    
    def evaluate(self, X: torch.Tensor) -> torch.Tensor:
        """Evaluate objectives - count ones and zeros."""
        # X: (batch, d)
        ones = X.sum(dim=1, dtype=torch.float32)
        zeros = (X.shape[1] - ones)
        
        if self.m == 2:
            # Minimize zeros, maximize ones (convert to minimization)
            return torch.stack([zeros, -ones], dim=1)
        else:
            # Single objective
            return zeros.unsqueeze(1)


class TestDiscreteAlgorithm(Algorithm):
    """
    Simple discrete algorithm for testing operators.
    Uses bitflip mutation and uniform crossover.
    """
    
    def __init__(
        self,
        pop_size: int,
        n_objs: int,
        dim: int,
        mutation_prob: float = 0.1,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.pop_size = pop_size
        self.n_objs = n_objs
        self.dim = dim
        
        if device is None:
            device = torch.get_default_device()
        self.device = device
        
        # Initialize boolean population
        population = torch.rand(self.pop_size, self.dim, device=device) > 0.5
        self.pop = Mutable(population)
        self.fit = Mutable(torch.full((self.pop_size, n_objs), torch.inf, device=device))
        
        # Operators
        self.mutation_op = Bitflip(prob=mutation_prob, bool_input=True)
        self.crossover_op = UniformRand()
    
    def init_step(self):
        """Initialize fitness."""
        self.fit = self.evaluate(self.pop)
    
    def step(self):
        """Evolution step."""
        # Selection: tournament (simplified - random selection for testing)
        indices = torch.randperm(self.pop_size, device=self.device)
        parents = self.pop[indices]
        
        # Crossover
        offspring = self.crossover_op(parents)
        
        # Mutation
        offspring = self.mutation_op(offspring)
        
        # Evaluate offspring
        off_fit = self.evaluate(offspring)
        
        # Merge and select best (simplified)
        merged_pop = torch.cat([self.pop, offspring], dim=0)
        merged_fit = torch.cat([self.fit, off_fit], dim=0)
        
        # Select best pop_size by fitness sum
        fit_sum = merged_fit.sum(dim=1)
        _, best_indices = torch.topk(fit_sum, self.pop_size, largest=False)
        
        self.pop = merged_pop[best_indices]
        self.fit = merged_fit[best_indices]


class TestOperatorImports(unittest.TestCase):
    """Test operator imports."""
    
    def test_selection_imports(self):
        """Test selection operators can be imported."""
        from operators import crowding_distance, non_dominate_rank
        self.assertTrue(callable(crowding_distance))
        self.assertTrue(callable(non_dominate_rank))
    
    def test_mutation_imports(self):
        """Test mutation operators can be imported."""
        from operators import bitflip, Bitflip
        self.assertTrue(callable(bitflip))
        self.assertTrue(callable(Bitflip))
    
    def test_crossover_imports(self):
        """Test crossover operators can be imported."""
        from operators import uniform_rand, UniformRand
        self.assertTrue(callable(uniform_rand))
        self.assertTrue(callable(UniformRand))
    
    def test_module_imports(self):
        """Test submodule imports."""
        from operators import selection, mutation, crossover
        self.assertTrue(hasattr(selection, 'non_dominate_rank'))
        self.assertTrue(hasattr(mutation, 'bitflip'))
        self.assertTrue(hasattr(crossover, 'uniform_rand'))


class TestBitflipMutation(unittest.TestCase):
    """Test bitflip mutation operator."""
    
    def setUp(self):
        self.device = torch.device('cpu')
        torch.manual_seed(42)
    
    def test_bitflip_function_bool_input(self):
        """Test bitflip with boolean input."""
        x = torch.tensor([[True, False, True, False]], device=self.device)
        prob = 0.5
        
        # Run multiple times to check probability
        flips = 0
        n_runs = 100
        for _ in range(n_runs):
            result = bitflip(x.clone(), prob, bool_input=True)
            flips += (result != x).sum().item()
        
        avg_flips = flips / n_runs
        expected = x.numel() * prob
        # Allow 30% deviation due to randomness
        self.assertAlmostEqual(avg_flips, expected, delta=expected * 0.3)
    
    def test_bitflip_class_bool_input(self):
        """Test Bitflip class with boolean input."""
        mut_op = Bitflip(prob=0.5, bool_input=True)
        x = torch.rand(10, 20, device=self.device) > 0.5
        
        result = mut_op(x)
        self.assertEqual(result.shape, x.shape)
        self.assertEqual(result.dtype, torch.bool)
    
    def test_bitflip_auto_detection(self):
        """Test automatic dtype detection."""
        x_bool = torch.rand(5, 10, device=self.device) > 0.5
        result = bitflip(x_bool, prob=0.3)
        self.assertEqual(result.dtype, torch.bool)


class TestUniformCrossover(unittest.TestCase):
    """Test uniform crossover operator."""
    
    def setUp(self):
        self.device = torch.device('cpu')
        torch.manual_seed(42)
    
    def test_uniform_crossover_shape(self):
        """Test output shape preservation."""
        x = torch.rand(20, 10, device=self.device) > 0.5
        result = uniform_rand(x)
        self.assertEqual(result.shape, x.shape)
    
    def test_uniform_crossover_bool(self):
        """Test crossover with boolean input."""
        x = torch.rand(10, 8, device=self.device) > 0.5
        result = uniform_rand(x)
        self.assertEqual(result.dtype, torch.bool)
    
    def test_uniform_crossover_values(self):
        """Test that offspring only contain values from parents."""
        # Create parents with distinct patterns
        x = torch.zeros(4, 8, device=self.device, dtype=torch.bool)
        x[0] = torch.tensor([True, True, True, True, False, False, False, False])
        x[1] = torch.tensor([False, False, False, False, True, True, True, True])
        x[2] = torch.tensor([True, True, False, False, True, True, False, False])
        x[3] = torch.tensor([False, False, True, True, False, False, True, True])
        
        result = uniform_rand(x)
        
        # Check each offspring has valid combination
        for i in range(0, len(result), 2):
            c1, c2 = result[i], result[i+1]
            # Each position should be from one of the parents
            for j in range(len(c1)):
                self.assertTrue(c1[j] == x[i][j] or c1[j] == x[i+1][j])
                self.assertTrue(c2[j] == x[i][j] or c2[j] == x[i+1][j])


class TestEvoxCompatibility(unittest.TestCase):
    """Test compatibility with Evox framework."""
    
    def setUp(self):
        self.device = torch.device('cpu')
        torch.manual_seed(42)
    
    def test_discrete_algorithm_workflow(self):
        """Test discrete algorithm with custom operators in Evox workflow."""
        pop_size = 20
        n_objs = 2
        dim = 10
        n_gen = 5
        
        # Create problem
        problem = DummyDiscreteProblem(d=dim, m=n_objs)
        
        # Create algorithm with discrete operators
        algorithm = TestDiscreteAlgorithm(
            pop_size=pop_size,
            n_objs=n_objs,
            dim=dim,
            mutation_prob=0.1,
            device=self.device
        )
        
        # Create workflow
        workflow = workflows.StdWorkflow(algorithm, problem, device=self.device)
        workflow.init_step()
        
        # Run for a few generations
        for _ in range(n_gen):
            workflow.step()
        
        # Check results
        final_pop = algorithm.pop
        final_fit = algorithm.fit
        
        self.assertEqual(final_pop.shape, (pop_size, dim))
        self.assertEqual(final_fit.shape, (pop_size, n_objs))
        self.assertEqual(final_pop.dtype, torch.bool)
    
    def test_operators_in_algorithm(self):
        """Test that operators work correctly within algorithm context."""
        dim = 10
        pop_size = 10
        
        # Create initial population
        pop = torch.rand(pop_size, dim, device=self.device) > 0.5
        
        # Apply crossover
        crossover_op = UniformRand()
        crossed = crossover_op(pop)
        self.assertEqual(crossed.shape, pop.shape)
        self.assertEqual(crossed.dtype, torch.bool)
        
        # Apply mutation
        mutation_op = Bitflip(prob=0.2, bool_input=True)
        mutated = mutation_op(crossed)
        self.assertEqual(mutated.shape, crossed.shape)
        self.assertEqual(mutated.dtype, torch.bool)


class TestOperatorEdgeCases(unittest.TestCase):
    """Test edge cases."""
    
    def setUp(self):
        self.device = torch.device('cpu')
    
    def test_bitflip_zero_prob(self):
        """Test bitflip with zero probability."""
        x = torch.rand(10, 10, device=self.device) > 0.5
        result = bitflip(x.clone(), prob=0.0, bool_input=True)
        self.assertTrue(torch.all(result == x))
    
    def test_bitflip_full_prob(self):
        """Test bitflip with 100% probability."""
        x = torch.rand(10, 10, device=self.device) > 0.5
        result = bitflip(x.clone(), prob=1.0, bool_input=True)
        self.assertTrue(torch.all(result == ~x))
    
    def test_crossover_batch_size(self):
        """Test crossover requires even batch size."""
        # Odd batch size should raise error
        x = torch.rand(5, 10, device=self.device) > 0.5
        with self.assertRaises(RuntimeError):
            uniform_rand(x)


def run_tests():
    """Run all tests."""
    print("=" * 60)
    print("Running Operator Tests")
    print("=" * 60)
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestOperatorImports))
    suite.addTests(loader.loadTestsFromTestCase(TestBitflipMutation))
    suite.addTests(loader.loadTestsFromTestCase(TestUniformCrossover))
    suite.addTests(loader.loadTestsFromTestCase(TestEvoxCompatibility))
    suite.addTests(loader.loadTestsFromTestCase(TestOperatorEdgeCases))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    print(f"Tests run: {result.testsRun}")
    print(f"Successes: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
