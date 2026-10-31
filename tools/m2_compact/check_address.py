"""Independent labelled NCHW tensors verify both physical layouts and padding."""
from pathlib import Path
import json
import numpy as np
R=Path(__file__).resolve().parents[2]/'outputs/modelopt_m2_compact_20261031_v1'
def main():
 hw=25600;n=4*48*hw
 logical=np.arange(n,dtype=np.uint32).reshape(4,48,hw)
 def packed(x,pad=0):
  c=x.shape[1];size=(c+31)//32*32;v=np.full((4,size,hw),pad,np.uint32);v[:,:c]=x
  return v.reshape(4,size//32,32,hw).transpose(0,1,3,2).reshape(-1,4)
 inp=packed(logical,0xffffffff);branch=packed(logical+20000000,0xeeeeeeee)
 w=np.arange(n//4,dtype=np.int64);b=w//(12*hw);within=w%(12*hw);tail=within>=8*hw;local=np.where(tail,within-8*hw,within);p=local//np.where(tail,4,8);piece=local%np.where(tail,4,8);c=np.where(tail,32,0)+4*piece;s=((b*2+tail)*hw+p)*8+piece
 assert np.all(inp[s]!=0xffffffff)and np.all(branch[s]!=0xeeeeeeee)
 unary=np.full_like(inp,0xdeadbeef);unary[s]=inp[s];unary[s[tail]+4]=0;assert np.array_equal(unary,packed(logical))
 cat=np.full((4*96*hw//4,4),0xdeadbeef,np.uint32);dst=((b*3+c//32)*hw+p)*8+c%32//4;bc=c+48;bd=((b*3+bc//32)*hw+p)*8+bc%32//4;cat[dst]=inp[s];cat[bd]=branch[s]
 assert np.array_equal(cat,packed(np.concatenate([logical,logical+20000000],axis=1)))
 result=dict(status='pass',independent_NCHW_unique_labels=True,unary_elements=int(unary.size),concat_elements=int(cat.size),poisoned_padding_not_read=True,all_expected_values_and_positions_exact=True)
 with(R/'ADDRESS_INDEPENDENT.json').open('x')as f:json.dump(result,f,indent=2)
 print(json.dumps(result))
if __name__=='__main__':main()
