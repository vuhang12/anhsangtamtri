import cv2,numpy as np,sys
inp,outp=sys.argv[1],sys.argv[2]
im=cv2.imread(inp); VY=1000
v=im[VY:1717,0:1200].copy(); H,W=v.shape[:2]
rng=np.random.default_rng(5)
def nz(a,s=3.0): return np.clip(a.astype(float)+rng.normal(0,s,a.shape),0,255).astype(np.uint8)
X0,X1=190,776
F=v.copy()
# rows 0-49 keep; 50-97 flipped sea
F[50:98,X0:X1]=v[2:50,X0:X1][::-1]
# rail band 98-136
for y in range(98,137):
    F[y,X0:X1]=v[y,300:350].mean(0)
# sea 137-284: mirrored tile of x195-350 going right from 350
st=v[:,195:350]; x=350; fl=True; sea=v.copy()
while x<X1:
    t=st[:,::-1] if fl else st; w=t.shape[1]; xe=min(X1,x+w)
    sea[:,x:xe]=t[:,:xe-x]; x=xe; fl=not fl
F[137:285,X0:X1]=sea[137:285,X0:X1]
F[137:285,X0:350]=v[137:285,X0:350]
# rows 285-640 : replicate column
col=v[285:640,330:352].mean(1,keepdims=True)
F[285:640,X0:X1]=np.repeat(col,X1-X0,1).astype(np.uint8)
# rows 322-525: real rails+sea strip x48-160 mirrored rightwards
st2=v[:,48:160]; x=160; fl=True; rl=v.copy()
while x<X1:
    t=st2[:,::-1] if fl else st2; w=t.shape[1]; xe=min(X1,x+w)
    rl[:,x:xe]=t[:,:xe-x]; x=xe; fl=not fl
F[322:528,X0:X1]=rl[322:528,X0:X1]
bar=v[340:404,150:162].mean(1,keepdims=True)
F[340:404,X0:X1]=np.repeat(bar,X1-X0,1).astype(np.uint8)
# rows 640-717 dark
dk=v[628:638,200:350].mean((0,1))
F[640:717,X0:X1]=dk.astype(np.uint8)
# soften rows boundary, add grain
F[50:717,X0:X1]=nz(cv2.GaussianBlur(F[50:717,X0:X1],(0,0),1.6),3)
m=np.zeros((H,W),np.uint8); m[50:717,X0:X1]=255
# protect chair 2 left edge & anything x>=X1
a=cv2.GaussianBlur(m,(0,0),2.5).astype(float)/255
a[:,X1-1:]=0; a[:50]=0; a[:,:X0-6]=0
out=(v*(1-a[...,None])+F*a[...,None]).astype(np.uint8)
res=im.copy(); res[VY:1717,0:1200]=out
cv2.imwrite(outp,res); cv2.imwrite('nz_'+outp,out)
