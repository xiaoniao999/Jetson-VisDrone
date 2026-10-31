"""Reproduce the diagnostic Half-output boundaries used in model6 oracle_v2.

Only for a fresh study directory; completed artifacts must not be overwritten.
"""
from pathlib import Path
import json,onnx
from onnx import helper as H,TensorProto as T
R=Path(__file__).resolve().parents[2]/'outputs/modelopt_m6_20261031_v1'
def main():
    d=R/'oracle_v2';(d/'graphs').mkdir(parents=True,exist_ok=False)
    for c in json.loads((R/'PLAN.json').read_text())['cases']:
        m=onnx.load(R/f'graphs/oracle_{c["index"]}_reference.onnx')
        prod={o:n for n in m.graph.node for o in n.output};add=next(n for n in m.graph.node if n.name==c['stem']+'/Add');dq=prod[add.input[0]]
        for n,name in [(dq.output[0],'reg'),(add.output[0],'neck')]:
            for z in m.graph.node:
                for k,x in enumerate(z.input):
                    if x==n:z.input[k]=name
                for k,x in enumerate(z.output):
                    if x==n:z.output[k]=name
            vi=[v for v in m.graph.value_info if v.name!=n];del m.graph.value_info[:];m.graph.value_info.extend(vi)
            m.graph.output.append(H.make_tensor_value_info(name,T.FLOAT16,[4,192,40,40]))
        onnx.checker.check_model(m);onnx.save(m,d/f'graphs/oracle_{c["index"]}_reference.onnx')
if __name__=='__main__':main()
