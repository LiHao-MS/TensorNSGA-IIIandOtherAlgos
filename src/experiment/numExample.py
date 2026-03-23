import time
import sys
import os

import torch
from evox.metrics import igd
from evox.problems.numerical import DTLZ2
from evox.workflows import StdWorkflow

# 添加项目源目录到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from algorithms import TensorNSGA3, NSGA3

if __name__ == "__main__":
    torch.set_default_device("cuda" if torch.cuda.is_available() else "cpu")

    algo1 = TensorNSGA3(pop_size=100, n_objs=3, lb=-torch.zeros(12), ub=torch.ones(12))
    algo2 = NSGA3(pop_size=100, n_objs=3, lb=-torch.zeros(12), ub=torch.ones(12))
    prob = DTLZ2(m=3)
    pf = prob.pf()
    workflow1 = StdWorkflow(algo1, prob)
    workflow1.init_step()
    jit_state_step1 = workflow1.step
    
    workflow2 = StdWorkflow(algo2, prob, device="cpu")
    workflow2.init_step()
    jit_state_step2 = workflow2.step

    t = time.time()
    for i in range(100):
        print(i)
        jit_state_step1()
        fit1 = workflow1.algorithm.fit
        fit1 = fit1[~torch.any(torch.isnan(fit1), dim=1)]
        print(f"Generation {i + 1} IGD: {igd(fit1, pf)}")
        
        jit_state_step2()
        fit2 = workflow2.algorithm.fit
        fit2 = fit2[~torch.any(torch.isnan(fit2), dim=1)]
        print(f"Generation {i + 1} IGD: {igd(fit2.to(device=torch.device("cuda")), pf)}") 
        print(f"Generation {i + 1} IGD difference: {igd(fit1, pf) - igd(fit2.to(device=torch.device("cuda")), pf)}")
        

    print(f"Total time: {time.time() - t} seconds")