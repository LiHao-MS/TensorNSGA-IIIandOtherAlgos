"""
实验状态管理模块
===============

提供实验状态管理功能：
- 任务状态追踪（待运行、运行中、已完成、失败）
- 断点续跑支持
- 即时数据记录（每个任务完成后立即保存）

用法:
    from exp_design.utils import ExperimentState, TaskInfo, TaskStatus
    
    state = ExperimentState(save_dir='./results', config_name='experiment')
    state.add_tasks(variants)
    
    # 运行任务
    for task in state.get_pending_tasks():
        result = run_experiment(task.variant)
        state.mark_task_complete(task.task_id, result)
"""

import os
import json
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Set, Callable
from datetime import datetime
from dataclasses import dataclass, field, asdict
from enum import Enum


class TaskStatus(Enum):
    """任务状态枚举"""
    PENDING = "pending"      # 待运行
    RUNNING = "running"      # 运行中
    SUCCESS = "success"      # 成功完成
    FAILED = "failed"        # 失败
    CANCELLED = "cancelled"  # 被取消


@dataclass
class TaskInfo:
    """任务信息数据类"""
    task_id: str                    # 任务唯一标识
    orig_idx: int                   # 原始索引
    display_idx: int                # 显示索引
    variant: Dict[str, Any]         # 任务配置
    status: str = "pending"         # 状态
    gpu_id: int = -1                # GPU ID (-1表示CPU)
    cpu_cores: Optional[str] = None # CPU核心绑定
    
    # 运行时信息
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    duration: Optional[float] = None
    
    # 结果信息
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    traceback: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TaskInfo':
        """从字典创建"""
        return cls(**data)


class ExperimentState:
    """
    实验状态管理器
    
    管理所有任务的状态，支持：
    - 即时保存每个任务的结果
    - 断点续跑（检测已完成的任务）
    - 任务状态追踪
    """
    
    def __init__(self, save_dir: str, config_name: str = "experiment"):
        """
        Args:
            save_dir: 保存目录路径
            config_name: 配置名称
        """
        self.save_dir = Path(save_dir)
        self.config_name = config_name
        
        # 创建子目录
        self.data_dir = self.save_dir / "data"
        self.logs_dir = self.save_dir / "logs"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        
        # 状态文件路径
        self.state_file = self.save_dir / f"{config_name}_state.json"
        self.summary_file = self.save_dir / f"{config_name}_summary.json"
        
        # 任务列表
        self.tasks: List[TaskInfo] = []
        self.task_map: Dict[str, TaskInfo] = {}  # task_id -> TaskInfo
        
        # 统计信息
        self.stats = {
            'total': 0,
            'pending': 0,
            'running': 0,
            'success': 0,
            'failed': 0,
            'cancelled': 0,
        }
        
        # 创建时间
        self.created_at = datetime.now().isoformat()
        self.updated_at = self.created_at
    
    def add_tasks(self, variants: List[Dict[str, Any]], 
                  task_id_func: Optional[Callable] = None) -> List[TaskInfo]:
        """
        添加任务到状态管理器
        
        Args:
            variants: 任务配置列表
            task_id_func: 生成task_id的函数，接收 variant 参数
        Returns:
            TaskInfo列表
        """
        tasks = []
        for i, variant in enumerate(variants):
            if task_id_func:
                task_id = task_id_func(variant)
            else:
                # 默认 task_id 生成
                task_id = f"task_{i:04d}"
            
            task = TaskInfo(
                task_id=task_id,
                orig_idx=i,
                display_idx=i + 1,
                variant=variant,
            )
            tasks.append(task)
            self.tasks.append(task)
            self.task_map[task_id] = task
        
        self._update_stats()
        self._save_state()
        return tasks
    
    def load_existing_state(self) -> bool:
        """
        加载已存在的状态文件
        
        用于断点续跑
        Returns:
            是否成功加载
        """
        if not self.state_file.exists():
            return False
        
        try:
            with open(self.state_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 加载任务
            self.tasks = [TaskInfo.from_dict(t) for t in data.get('tasks', [])]
            self.task_map = {t.task_id: t for t in self.tasks}
            
            # 加载统计
            self.stats = data.get('stats', self.stats)
            self.created_at = data.get('created_at', self.created_at)
            self.updated_at = datetime.now().isoformat()
            
            print(f"[Resume] Loaded {len(self.tasks)} tasks from {self.state_file}")
            print(f"[Resume] Completed: {self.stats['success']}, Failed: {self.stats['failed']}, "
                  f"Pending: {self.stats['pending']}")
            
            return True
            
        except Exception as e:
            print(f"[Resume] Failed to load state: {e}")
            return False
    
    def get_pending_tasks(self) -> List[TaskInfo]:
        """获取待运行的任务"""
        return [t for t in self.tasks if t.status == TaskStatus.PENDING.value]
    
    def get_completed_task_ids(self) -> Set[str]:
        """获取已完成的任务ID集合"""
        return {t.task_id for t in self.tasks 
                if t.status in (TaskStatus.SUCCESS.value, TaskStatus.FAILED.value)}
    
    def mark_task_start(self, task_id: str, gpu_id: int = -1, cpu_cores: Optional[str] = None):
        """标记任务开始运行"""
        task = self.task_map.get(task_id)
        if task:
            task.status = TaskStatus.RUNNING.value
            task.gpu_id = gpu_id
            task.cpu_cores = cpu_cores
            task.start_time = time.time()
            self._update_stats()
            self._save_state()
    
    def mark_task_complete(self, task_id: str, result: Dict[str, Any]):
        """
        标记任务完成并立即保存结果
        
        这是即时数据记录的关键方法
        """
        task = self.task_map.get(task_id)
        if task:
            task.status = result.get('status', TaskStatus.SUCCESS.value)
            task.end_time = time.time()
            task.duration = task.end_time - task.start_time if task.start_time else None
            task.result = result
            task.error = result.get('error')
            task.traceback = result.get('_traceback')
            
            # 立即保存任务结果到独立文件
            self._save_task_result(task)
            
            # 更新状态
            self._update_stats()
            self._save_state()
            self._save_summary()
    
    def mark_task_failed(self, task_id: str, error: str, traceback: Optional[str] = None):
        """标记任务失败"""
        task = self.task_map.get(task_id)
        if task:
            task.status = TaskStatus.FAILED.value
            task.end_time = time.time()
            task.duration = task.end_time - task.start_time if task.start_time else None
            task.error = error
            task.traceback = traceback
            
            # 立即保存
            self._save_task_result(task)
            self._update_stats()
            self._save_state()
            self._save_summary()
    
    def _save_task_result(self, task: TaskInfo):
        """
        立即保存单个任务结果到文件
        
        文件格式: data/{config_name}_task_{display_idx:04d}_{task_id}.json
        """
        result_file = self.data_dir / f"{self.config_name}_task_{task.display_idx:04d}_{task.task_id}.json"
        
        # 构建完整的结果数据
        data = {
            'task_id': task.task_id,
            'display_idx': task.display_idx,
            'orig_idx': task.orig_idx,
            'status': task.status,
            'gpu_id': task.gpu_id,
            'cpu_cores': task.cpu_cores,
            'variant': task.variant,
            'start_time': task.start_time,
            'end_time': task.end_time,
            'duration': task.duration,
            'error': task.error,
        }
        
        # 添加实验结果
        if task.result:
            data['result'] = task.result
        
        # 保存到文件
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, default=str)
    
    def _save_state(self):
        """保存状态文件"""
        self.updated_at = datetime.now().isoformat()
        
        data = {
            'config_name': self.config_name,
            'save_dir': str(self.save_dir),
            'created_at': self.created_at,
            'updated_at': self.updated_at,
            'tasks': [t.to_dict() for t in self.tasks],
            'stats': self.stats,
        }
        
        # 原子写入：先写入临时文件，再重命名
        temp_file = self.state_file.with_suffix('.tmp')
        with open(temp_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, default=str)
        temp_file.replace(self.state_file)
    
    def _save_summary(self):
        """保存摘要文件"""
        summary = {
            'config_name': self.config_name,
            'created_at': self.created_at,
            'updated_at': datetime.now().isoformat(),
            'stats': self.stats,
            'completed_tasks': [
                {
                    'task_id': t.task_id,
                    'display_idx': t.display_idx,
                    'status': t.status,
                    'variant': t.variant,
                    'duration': t.duration,
                }
                for t in self.tasks if t.status != TaskStatus.PENDING.value
            ],
        }
        
        with open(self.summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, default=str)
    
    def _update_stats(self):
        """更新统计信息"""
        self.stats = {
            'total': len(self.tasks),
            'pending': sum(1 for t in self.tasks if t.status == TaskStatus.PENDING.value),
            'running': sum(1 for t in self.tasks if t.status == TaskStatus.RUNNING.value),
            'success': sum(1 for t in self.tasks if t.status == TaskStatus.SUCCESS.value),
            'failed': sum(1 for t in self.tasks if t.status == TaskStatus.FAILED.value),
            'cancelled': sum(1 for t in self.tasks if t.status == TaskStatus.CANCELLED.value),
        }
    
    def get_all_results(self) -> List[Dict[str, Any]]:
        """获取所有任务结果（用于最终汇总）"""
        results = []
        for task in self.tasks:
            if task.result:
                result = dict(task.result)
                result['task_id'] = task.task_id
                result['display_idx'] = task.display_idx
                results.append(result)
        return results
    
    def print_progress(self):
        """打印进度信息"""
        completed = self.stats['success'] + self.stats['failed']
        total = self.stats['total']
        percent = (completed / total * 100) if total > 0 else 0
        
        print(f"[Progress] {completed}/{total} ({percent:.1f}%) | "
              f"Success: {self.stats['success']}, Failed: {self.stats['failed']}, "
              f"Pending: {self.stats['pending']}")
