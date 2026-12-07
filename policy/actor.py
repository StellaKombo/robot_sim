"""Metadata-driven, batched inference for the G1 walking ONNX export."""

import json
import numpy as np
import onnx
import onnxruntime as ort
import torch


def parse_metadata(value):
    try:
        return json.loads(value)
    except ValueError:
        parts = [part.strip() for part in value.split(',')]
        try:
            return [float(part) for part in parts]
        except ValueError:
            return parts if len(parts) > 1 else value


class WalkingActor:
    def __init__(self, path, threads=1):
        model = onnx.load(str(path))
        onnx.checker.check_model(model)
        self.meta = {item.key: parse_metadata(item.value) for item in model.metadata_props}
        expected = ['base_ang_vel', 'projected_gravity', 'command', 'phase',
                    'joint_pos', 'joint_vel', 'actions']
        if self.meta.get('observation_names') != expected or len(model.graph.input) != 1:
            raise ValueError('Expected the feed-forward G1 velocity-policy observation contract')
        self.nu = len(self.meta['joint_names'])
        if (model.graph.input[0].type.tensor_type.shape.dim[-1].dim_value != 11+3*self.nu
                or model.graph.output[0].type.tensor_type.shape.dim[-1].dim_value != self.nu):
            raise ValueError('ONNX dimensions disagree with joint metadata')
        for value in [*model.graph.input, *model.graph.output]:
            value.type.tensor_type.shape.dim[0].dim_param = 'batch'
        del model.graph.value_info[:]
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(model.SerializeToString(), options,
                                            providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def __call__(self, observations):
        is_tensor = isinstance(observations, torch.Tensor)
        values = observations.detach().cpu().numpy() if is_tensor else observations
        actions = self.session.run([self.output_name],
                                   {self.input_name: np.asarray(values, np.float32)})[0]
        return torch.from_numpy(actions).to(observations.device) if is_tensor else actions


def load_policy(path, device=None):
    return WalkingActor(path)
