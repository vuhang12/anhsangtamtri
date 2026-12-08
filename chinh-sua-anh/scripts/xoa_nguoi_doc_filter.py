import cv2,numpy as np
U='/root/.claude/uploads/d9f77b69-531d-59ab-8569-ade75d526618/'
Y0=1150; X1=520
cfg={
1:dict(f='1a02cdad-image.jpg',
  hair=[(0,60),(60,72),(100,150),(125,260),(150,330),(170,385),(0,392)],
  body=[(0,392),(170,385),(195,430),(215,600),(288,740),(284,862),(235,915),(45,930),(0,930)],
  thr=48, src=(300,372)),
2:dict(f='cfc1587b-image.jpg',
  hair=[(0,75),(70,80),(175,170),(175,300),(262,300),(262,410),(0,420)],
  body=[(0,420),(250,408),(330,470),(335,640),(330,780),(320,870),(200,940),(40,950),(0,950)],
  thr=62, src=(335,408)),
}
for n,c in [(1,cfg[1])]:
    im=cv2.imread(U+c['f']); crop=im[Y0:Y0+1000,0:X1].copy()
    L=crop.astype(int).mean(2)
    H,W=L.shape
    pm=np.zeros((H,W),np.uint8); cv2.fillPoly(pm,[np.array(c['body'],np.int32)],255)
    hm=np.zeros((H,W),np.uint8); cv2.fillPoly(hm,[np.array(c['hair'],np.int32)],255)
    # body: dark pixels inside polygon (wicker bright is kept)
    dark=((L<c['thr'])&(pm>0)).astype(np.uint8)*255
    dark=cv2.dilate(dark,np.ones((3,3),np.uint8),iterations=2)
    dark&=pm
    # build background strip from clear area
    s0,s1=c['src']; strip=crop[:,s0:s1]
    bg=crop.copy()
    x=s0; flip=True
    while x>0:
        t=strip[:,::-1] if flip else strip
        w=t.shape[1]; xs=max(0,x-w)
        bg[:,xs:x]=t[:,w-(x-xs):]
        x=xs; flip=not flip
    bg=cv2.GaussianBlur(bg,(0,0),3)
    out=crop.copy()
    a=cv2.GaussianBlur(dark,(0,0),1.5).astype(float)/255
    out=(out*(1-a[...,None])+bg*a[...,None]).astype(np.uint8)
    # hair/sea
    cut=378 if n==1 else 409
    hmask=cv2.dilate(hm,np.ones((3,3),np.uint8),iterations=4); hmask[cut:]=0
    ss0,ss1=(175,330) if n==1 else (245,345)
    sea=out.copy(); st=out[:,ss0:ss1]; x=ss0; fl=True
    while x>0:
        t=st[:,::-1] if fl else st; w=t.shape[1]; xs=max(0,x-w)
        sea[:,xs:x]=t[:,w-(x-xs):]; x=xs; fl=not fl
    sea=cv2.GaussianBlur(sea,(0,0),1.0)
    top=cv2.dilate(hmask,np.ones((3,3),np.uint8),iterations=8); top[88:]=0; hmask[:88]=0
    out=cv2.inpaint(out,top,7,cv2.INPAINT_TELEA) if True else out
    sea[:92]=out[:92]
    ha=cv2.GaussianBlur(hmask,(0,0),3).astype(float)/255
    out=(out*(1-ha[...,None])+sea*ha[...,None]).astype(np.uint8)
    # re-impose original wicker rail below hair region? rail is below polygon cut; ok
    res=im.copy(); res[Y0:Y0+1000,0:X1]=out
    cv2.imwrite(f'pout{n}.png',res)
    cv2.imwrite(f'poc{n}.png',out)
