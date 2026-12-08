import cv2,numpy as np,sys
U='/root/.claude/uploads/d9f77b69-531d-59ab-8569-ade75d526618/'
Y0=700; W=1100; H=1017
def poly(pts,shape):
    m=np.zeros(shape,np.uint8); cv2.fillPoly(m,[np.array(pts,np.int32)],255); return m
def mtile(img,s0,s1,x_end):
    """fill columns [0,x_end) by mirrored tiling of strip img[:,s0:s1] going leftwards from x_end"""
    out=img.copy(); st=img[:,s0:s1]; x=x_end; fl=True
    while x>0:
        t=st[:,::-1] if fl else st; w=t.shape[1]; xs=max(0,x-w)
        out[:,xs:x]=t[:,w-(x-xs):]; x=xs; fl=not fl
    return out
rng=np.random.default_rng(1)
def nz(a,s=3.5): return np.clip(a.astype(float)+rng.normal(0,s,a.shape),0,255).astype(np.uint8)
def run(f,outname,thr):
    im=cv2.imread(U+f); c=im[Y0:Y0+H,0:W].copy(); out=c.copy()
    L=c.astype(int).mean(2); sh=L.shape
    # --- sea layer
    sea=mtile(c,600,860,600)           # horizontally mirrored sea tile
    S=c.copy()
    S[95:345,0:600]=sea[95:345,0:600]
    S[345:400,0:600]=S[290:345,0:600][::-1]
    # rail rows 398-436 : extrapolate from left clear columns
    for y in range(398,436):
        S[y,0:600]=c[y,2:30].mean(0)
    S[436:590,0:600]=S[190:344,0:600][::-1]
    S[95:590,0:600]=S[95:590,0:600]+0
    S[95:590,0:600]=cv2.GaussianBlur(S[95:590,0:600],(0,0),1.0)
    A=poly([(35,265),(110,262),(160,150),(185,85),(260,60),(340,80),(420,170),(455,250),(480,330),(540,385),(545,408),(480,408),(360,412),(235,415),(250,520),(200,545),(60,535),(35,520)],sh)
    B=poly([(185,412),(545,408),(550,592),(190,592)],sh)
    sea_mask=cv2.bitwise_or(A,B)
    # keep wicker top rail of chair (bright brown) & anything below its edge
    sea_mask=cv2.dilate(sea_mask,np.ones((3,3),np.uint8),iterations=3)
    # do not touch rows >590
    sea_mask[592:]=0
    # protect chair top rail: pixels right of x=360 and below line
    ys,xs=np.mgrid[0:H,0:W]
    edge=410-(xs-360)*0.13
    prot=(xs>=360)&(ys>=edge-4)
    sea_mask[prot]=0
    a=cv2.GaussianBlur(sea_mask,(0,0),2).astype(float)/255
    out=(out*(1-a[...,None])+nz(S)*a[...,None]).astype(np.uint8)
    # head top: horizon area rows 55-95
    ht=poly([(150,50),(300,50),(420,170),(100,160)],sh); ht[96:]=0; ht[:76]=0
    out=cv2.inpaint(out,cv2.dilate(ht,np.ones((3,3),np.uint8),iterations=3),6,cv2.INPAINT_TELEA)
    # --- rail zone rows 590-830, x 150..390 : horizontal mirrored tile of x 95-145
    R=poly([(165,590),(385,590),(388,832),(160,832)],sh)
    Rm=((L<thr+10)&(R>0)).astype(np.uint8)*255
    Rm=cv2.dilate(Rm,np.ones((3,3),np.uint8),iterations=3)&R
    tl=c.copy(); col=c[:,120:150].mean(1,keepdims=True)
    tl[:,150:420]=np.repeat(col,270,1).astype(np.uint8)
    a=cv2.GaussianBlur(Rm,(0,0),1.5).astype(float)/255
    out=(out*(1-a[...,None])+nz(tl)*a[...,None]).astype(np.uint8)
    # --- lower dress region rows 832-935
    D=poly([(160,832),(388,832),(392,938),(172,938)],sh)
    Dm=cv2.dilate(((L<thr+10)&(D>0)).astype(np.uint8)*255,np.ones((3,3),np.uint8),iterations=2)&D
    dark=np.zeros_like(out); dark[:]=np.median(c[900:935,205:215].reshape(-1,3),0)
    a=cv2.GaussianBlur(Dm,(0,0),1.5).astype(float)/255
    out=(out*(1-a[...,None])+nz(dark,4)*a[...,None]).astype(np.uint8)
    # --- lattice region: x 370..630, rows 430..930
    stp=cv2.morphologyEx(c[:,625:735],cv2.MORPH_CLOSE,np.ones((11,11),np.uint8))
    rm=cv2.GaussianBlur(stp.mean(1,keepdims=True),(0,0),sigmaX=0.1,sigmaY=2.0)
    lt=c.copy(); lt[:,:625]=np.repeat(rm,625,1).astype(np.uint8)
    Lp=poly([(372,430),(625,430),(625,935),(372,935)],sh)
    skin=poly([(505,470),(565,470),(605,520),(618,575),(600,615),(540,605),(508,560)],sh)
    Lm=((L<thr)&(Lp>0)).astype(np.uint8)*255
    cc=c.astype(int)
    th=cv2.morphologyEx(L.astype(np.float32),cv2.MORPH_TOPHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
    strand=((((cc[...,2]-cc[...,0])>14)&(L>18))|(th>9)).astype(np.uint8)
    nl,lab,stt,_=cv2.connectedComponentsWithStats(strand,connectivity=8)
    big=np.zeros(nl,np.uint8); big[1:]=(stt[1:,cv2.CC_STAT_AREA]>=40); strand=(big[lab]*255).astype(np.uint8)
    strand=cv2.bitwise_and(strand,Lp)
    strand=cv2.bitwise_and(strand,cv2.bitwise_not(skin))
    Lm=cv2.bitwise_or(Lm,skin)
    Lm=cv2.dilate(Lm,np.ones((3,3),np.uint8),iterations=2)&Lp
    Lm=cv2.bitwise_and(Lm,cv2.bitwise_not(strand))
    a=cv2.GaussianBlur(Lm,(0,0),3).astype(float)/255
    orig=out.copy()
    out=(out*(1-a[...,None])+nz(lt)*a[...,None]).astype(np.uint8)
    keep=(strand>0)&(a>0.02)
    out[keep]=orig[keep]
    # rebuild strands lost under the arm by copying a matching lattice patch
    hole=cv2.dilate(skin,np.ones((3,3),np.uint8),iterations=4)
    bx0,by0,bx1,by1=495,460,630,625
    T=strand[by0:by1,bx0:bx1].astype(np.float32)
    Mk=(hole[by0:by1,bx0:bx1]==0).astype(np.float32)
    rs=(strand[:,420:600]>0).sum(1).astype(float); base=np.median(rs[440:930])
    rail=(rs>2.2*base); rail=cv2.dilate(rail.astype(np.uint8)[:,None],np.ones((9,1),np.uint8))[:,0]>0
    strand_nr=strand.copy(); strand_nr[rail]=0
    reg=strand_nr[430:935,372:640].astype(np.float32)
    res=cv2.matchTemplate(reg,T,cv2.TM_SQDIFF,mask=Mk)
    oy,ox=by0-430,bx0-372
    res[max(0,oy-60):oy+60,max(0,ox-60):ox+60]=np.inf
    _,_,mn,_=cv2.minMaxLoc(res)
    sx,sy=mn[0]+372,mn[1]+430
    src_s=strand_nr[sy:sy+(by1-by0),sx:sx+(bx1-bx0)]
    src_c=out[sy:sy+(by1-by0),sx:sx+(bx1-bx0)]
    hh=hole[by0:by1,bx0:bx1]>0
    paste=hh&(src_s>0)&(strand[by0:by1,bx0:bx1]==0)
    sub=out[by0:by1,bx0:bx1]; sub[paste]=src_c[paste]
    print('patch from',sx,sy)
    res=im.copy(); res[Y0:Y0+H,0:W]=out
    cv2.imwrite(outname,res)
    cv2.imwrite('lz_'+outname,out[0:1017,0:800])
run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
