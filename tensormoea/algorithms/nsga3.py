from typing import Callable, Optional

import torch
from evox.core import Algorithm, Mutable
from evox.operators.crossover import simulated_binary
from evox.operators.mutation import polynomial_mutation
from evox.operators.sampling import uniform_sampling
from evox.operators.selection import tournament_selection_multifit
from evox.utils import clamp

# from tensormoea.operators.selection import non_dominate_rank_platemo as non_dominate_rank
from tensormoea.operators.selection import non_dominate_rank

class NSGA3(Algorithm):
    """
    An implementation of NSGA-III that strictly follows PlatEMO's MATLAB logic.
    """

    def __init__(
        self,
        pop_size: int,
        n_objs: int,
        lb: torch.Tensor,
        ub: torch.Tensor,
        selection_op: Optional[Callable] = None,
        mutation_op: Optional[Callable] = None,
        crossover_op: Optional[Callable] = None,
        data_type: Optional[torch.dtype] = None,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.pop_size = pop_size
        self.n_objs = n_objs
        if device is None:
            device = torch.device("cpu")
        
        # Ensure lb and ub are on the correct device
        self.lb = lb.to(device=device)
        self.ub = ub.to(device=device)
        self.dim = lb.shape[0]

        self.selection = selection_op or tournament_selection_multifit
        self.mutation = mutation_op or polynomial_mutation
        self.crossover = crossover_op or simulated_binary

        # Initialize population
        if data_type == torch.bool:
            population = torch.rand(self.pop_size, self.dim, device=device)
            population = population > 0.5
        else:
            length = self.ub - self.lb
            population = torch.rand(self.pop_size, self.dim, device=device)
            population = length * population + self.lb

        self.pop = Mutable(population)
        self.fit = Mutable(torch.full((self.pop_size, self.n_objs), torch.inf, device=device))
        self.rank = Mutable(torch.full((self.pop_size,), torch.inf, device=device))
        self.ref = uniform_sampling(self.pop_size, self.n_objs)[0].to(device=device)

    def init_step(self):
        self.fit = self.evaluate(self.pop)
        self.rank = non_dominate_rank(self.fit)

    def step(self):
        """
        Perform the optimization step strictly following PlatEMO's logic.
        """
        device = self.pop.device

        # 1. Mating Selection & Offspring Generation
        # Note: NSGA-III typically uses random selection or tournament, keeping tournament here as per original
        mating_pool = self.selection(self.pop_size, [self.rank]) # Usually NSGA-III uses random mating, but keeping interface
        crossovered = self.crossover(self.pop[mating_pool])
        offspring = self.mutation(crossovered, self.lb, self.ub)
        offspring = clamp(offspring, self.lb, self.ub)
        off_fit = self.evaluate(offspring)

        # 2. Merge Population
        merge_pop = torch.cat([self.pop, offspring], dim=0)
        merge_fit = torch.cat([self.fit, off_fit], dim=0)
        
        # Ideal Point (Zmin)
        z_min = torch.min(merge_fit, dim=0)[0]

        # 3. Non-dominated Sorting
        # rank: 0-based front index
        rank = non_dominate_rank(merge_fit)
        
        # 4. Select the first N solutions (Standard Environmental Selection Structure)
        # Calculate how many individuals to select from each front
        N = self.pop_size
        
        # Find the max front index we need to include
        # Get unique ranks and sort them (though non_dominate_rank usually handles this, we process carefully)
        
        # Count elements in each front to determine the splitting front
        max_rank = int(torch.max(rank).item())
        selected_count = 0
        split_rank = 0
        
        for r in range(max_rank + 1):
            count = torch.sum(rank == r).item()
            if selected_count + count > N:
                split_rank = r
                break
            selected_count += count
            
        # Indices of individuals in fronts < split_rank (Always accepted)
        mask_next = rank < split_rank
        indices_next = torch.nonzero(mask_next).squeeze(1)
        
        # Indices of individuals in front == split_rank (Candidates)
        mask_last = rank == split_rank
        indices_last = torch.nonzero(mask_last).squeeze(1)
        
        # 5. Last Selection (The complex logic)
        num_to_select = N - indices_next.shape[0]
        
        if num_to_select > 0:
            # Prepare data for LastSelection
            # We need the objective values of the accepted set and the candidate set
            pop_obj_next = merge_fit[indices_next]
            pop_obj_last = merge_fit[indices_last]
            
            # Call the python implementation of LastSelection
            chosen_mask = self._environmental_selection(
                pop_obj_next, 
                pop_obj_last, 
                num_to_select, 
                self.ref, 
                z_min
            )
            
            # Add selected candidates from the last front
            final_last_indices = indices_last[chosen_mask]
            final_indices = torch.cat([indices_next, final_last_indices])
        else:
            final_indices = indices_next

        # 6. Update Population and Fitness
        self.pop = merge_pop[final_indices]
        self.fit = merge_fit[final_indices]

    def _environmental_selection(self, pop_obj1, pop_obj2, K, Z, Zmin):
        """
        Reimplementation of PlatEMO's LastSelection function.
        
        Args:
            pop_obj1: Objectives of solutions already selected (Fronts 1 to L-1) [N1, M]
            pop_obj2: Objectives of candidate solutions (Front L) [N2, M]
            K: Number of solutions to select from pop_obj2
            Z: Reference points [NZ, M]
            Zmin: Ideal point [M]
        
        Returns:
            torch.BoolTensor: A mask of size [N2] indicating which solutions in pop_obj2 are selected.
        """
        device = pop_obj1.device
        N1 = pop_obj1.shape[0]
        N2 = pop_obj2.shape[0]
        NZ = Z.shape[0]
        M = Z.shape[1]

        # Combine populations for normalization calculation
        # PopObj = [PopObj1; PopObj2] - repmat(Zmin, ...)
        pop_obj = torch.cat([pop_obj1, pop_obj2], dim=0) - Zmin.unsqueeze(0)
        
        # --- Normalization (Strictly matching PlatEMO) ---
        
        # Detect extreme points
        # w = zeros(M) + 1e-6 + eye(M)
        w = torch.eye(M, device=device) + 1e-6
        extreme_indices = []
        
        for i in range(M):
            # weighted_obj = PopObj ./ w(i, :)
            weighted_obj = pop_obj / w[i].unsqueeze(0)
            # Find max across objectives for each individual: max(weighted_obj, [], 2)
            max_val, _ = torch.max(weighted_obj, dim=1)
            # Find min across individuals: min(...)
            min_idx = torch.argmin(max_val)
            extreme_indices.append(min_idx)
            
        extreme_indices = torch.tensor(extreme_indices, device=device)
        extreme_points = pop_obj[extreme_indices]
        
        # Calculate intercepts
        # Hyperplane = PopObj(Extreme,:)\ones(M,1)
        # Use linalg.solve. Note: extreme_points might be singular.
        try:
            # Check rank or use det/cond if needed, but try-except is robust for singular matrix
            if torch.linalg.matrix_rank(extreme_points) == M:
                hyperplane = torch.linalg.solve(extreme_points, torch.ones(M, device=device))
                intercepts = 1.0 / hyperplane
            else:
                intercepts = torch.max(pop_obj, dim=0)[0]
        except RuntimeError:
             intercepts = torch.max(pop_obj, dim=0)[0]

        # Handle NaN/Inf in intercepts (Matlab: if any(isnan(a)) -> max(PopObj))
        if torch.any(torch.isnan(intercepts)) or torch.any(torch.isinf(intercepts)) or torch.any(intercepts <= 1e-6):
             intercepts = torch.max(pop_obj, dim=0)[0]
             
        # Normalize
        pop_obj_norm = pop_obj / intercepts.unsqueeze(0)
        
        # --- Associate each solution with one reference point ---
        
        # Calculate distances
        # Cosine = 1 - pdist2(PopObj, Z, 'cosine')
        # PyTorch implementation of cosine similarity
        # Normalize rows to unit vectors
        norm_pop = torch.norm(pop_obj_norm, dim=1, keepdim=True).clamp_min(1e-10)
        pop_normalized = pop_obj_norm / norm_pop
        
        norm_Z = torch.norm(Z, dim=1, keepdim=True).clamp_min(1e-10)
        Z_normalized = Z / norm_Z
        
        # Cosine similarity matrix: [N1+N2, NZ]
        cosine_sim = torch.matmul(pop_normalized, Z_normalized.T)
        
        # Distance = repmat(sqrt(sum(PopObj.^2,2)),1,NZ) .* sqrt(1-Cosine.^2)
        dist_term1 = norm_pop.repeat(1, NZ)
        # clamp to avoid nan in sqrt due to precision issues
        sin_theta = torch.sqrt((1 - cosine_sim**2).clamp_min(0)) 
        distances = dist_term1 * sin_theta
        
        # Associate: [d, pi] = min(Distance', [], 1)
        # pi is the index of nearest reference point for each solution
        d_vals, pi_indices = torch.min(distances, dim=1) # Shape: [N1+N2]
        
        # --- Niche Count (rho) ---
        # rho = hist(pi(1:N1), 1:NZ)
        pi_n1 = pi_indices[:N1]
        rho = torch.bincount(pi_n1, minlength=NZ).float() # Use float for calculations, though logic is int
        
        # --- Selection Loop ---
        choose = torch.zeros(N2, dtype=torch.bool, device=device)
        z_choose = torch.ones(NZ, dtype=torch.bool, device=device) # Active reference points
        
        pi_n2 = pi_indices[N1:] # Association for candidate solutions
        d_n2 = d_vals[N1:]      # Distances for candidate solutions
        
        num_chosen = 0
        while num_chosen < K:
            # Temp = find(Zchoose)
            temp_indices = torch.nonzero(z_choose).squeeze(1)
            
            if temp_indices.numel() == 0:
                break # Should not happen theoretically if K is valid
                
            # Jmin = find(rho(Temp)==min(rho(Temp)))
            min_rho_val = torch.min(rho[temp_indices])
            j_min_candidates = temp_indices[rho[temp_indices] == min_rho_val]
            
            # j = Temp(Jmin(randi(length(Jmin)))) -> Randomly pick one ref point with min rho
            idx_rand = torch.randint(0, j_min_candidates.shape[0], (1,)).item()
            j = j_min_candidates[idx_rand]
            
            # I = find(Choose==0 & pi(N1+1:end)==j)
            # Candidates in Pop2 that are not yet chosen AND associated with ref point j
            i_indices = torch.nonzero((~choose) & (pi_n2 == j)).squeeze(1)
            
            if i_indices.numel() > 0:
                # if rho(j) == 0: Select nearest
                if rho[j] == 0:
                    # [~, s] = min(d(N1+I))
                    d_candidates = d_n2[i_indices]
                    s_idx_local = torch.argmin(d_candidates)
                    s = i_indices[s_idx_local]
                else:
                    # else: Select random
                    rand_idx = torch.randint(0, i_indices.shape[0], (1,)).item()
                    s = i_indices[rand_idx]
                
                # Choose(I(s)) = true
                choose[s] = True
                # rho(j) = rho(j) + 1
                rho[j] += 1
                num_chosen += 1
            else:
                # Zchoose(j) = false
                z_choose[j] = False
                
        return choose