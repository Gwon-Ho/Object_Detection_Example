"""검증 사진의 오답을 놓침·헛것·오인·위치·중복으로 나누고 그림으로 저장한다. 초록=정답, 빨강=예측.

사용법: python error_analysis.py weights/exp1_best.pt 640 오답_exp1   (글꼴 경로는 Windows 기준)
"""
import sys,glob,os,csv,math
from collections import Counter,defaultdict
from PIL import Image,ImageDraw,ImageFont
from ultralytics import YOLO
weights,imgsz,out=sys.argv[1],int(sys.argv[2]),sys.argv[3]
NM=['excavator','dump_truck','wheel_loader'];KO=['굴착기','덤프트럭','휠로더']
F=ImageFont.truetype('C:/Windows/Fonts/malgun.ttf',17)
def iou(a,b):
    w=min(a[2],b[2])-max(a[0],b[0]);h=min(a[3],b[3])-max(a[1],b[1])
    if w<=0 or h<=0:return 0
    A=lambda r:(r[2]-r[0])*(r[3]-r[1]);return w*h/(A(a)+A(b)-w*h)
def main():
    m=YOLO(weights);fs=sorted(glob.glob('dataset/images/val/*'))
    os.makedirs(out,exist_ok=True)
    C=Counter();size=defaultdict(Counter);rows=[];bad=[]
    for f in fs:
        r=m.predict(f,conf=.25,iou=.7,imgsz=imgsz,verbose=False)[0];H,W=r.orig_shape
        P=[(b.xyxy[0].tolist(),int(b.cls),float(b.conf)) for b in r.boxes]
        G=[]
        for l in open(f.replace('images','labels').rsplit('.',1)[0]+'.txt'):
            c,x,y,w,h=map(float,l.split());G.append(([(x-w/2)*W,(y-h/2)*H,(x+w/2)*W,(y+h/2)*H],int(c)))
        ug=set();up=set();E=[]
        def match(cond):
            for v,i,j in sorted(((iou(g[0],p[0]),i,j) for i,g in enumerate(G) for j,p in enumerate(P)),reverse=True):
                if i in ug or j in up or not cond(v,G[i],P[j]):continue
                ug.add(i);up.add(j);yield v,i,j
        res={}
        for v,i,j in match(lambda v,g,p:v>=.5 and g[1]==p[1]):res[i]='정답'
        for v,i,j in match(lambda v,g,p:v>=.5):res[i]='오인';E.append(('오인',G[i][1],P[j][1],G[i][0],P[j][0],P[j][2]))
        for v,i,j in match(lambda v,g,p:v>=.2 and g[1]==p[1]):res[i]='위치';E.append(('위치',G[i][1],P[j][1],G[i][0],P[j][0],P[j][2]))
        for i,g in enumerate(G):
            if i not in ug:res[i]='놓침';E.append(('놓침',g[1],None,g[0],None,0))
            s=math.sqrt((g[0][2]-g[0][0])*(g[0][3]-g[0][1])/(W*H));size['소(<15%)' if s<.15 else '중(15~40%)' if s<.4 else '대(>40%)'][res[i]]+=1
            C[KO[g[1]],res[i]]+=1
        for j,p in enumerate(P):
            if j not in up:
                k='중복' if any(iou(p[0],g[0])>=.5 for g in G) else '헛것';E.append((k,None,p[1],None,p[0],p[2]));C[KO[p[1]],k]+=1
        n=os.path.basename(f)
        for e in E:rows.append([n,e[0],KO[e[1]] if e[1] is not None else '',KO[e[2]] if e[2] is not None else '',f'{e[5]:.2f}'])
        if E:bad.append((n,f,E))
    csv.writer(open(f'{out}/오답목록.csv','w',newline='',encoding='utf-8-sig')).writerows([['사진','종류','정답','예측','확신도']]+rows)
    print('사진',len(fs),'오답사진',len(bad));[print(k,v) for k,v in sorted(C.items())]
    for k,v in size.items():print(k,sum(v.values()),dict(v))
    print(Counter((r[2],r[3]) for r in rows if r[1]=='오인'))
    S=400
    for pg in range(0,len(bad),12):
        sh=Image.new('RGB',(4*S,3*(S+28)),'white');d0=ImageDraw.Draw(sh)
        for q,(n,f,E) in enumerate(bad[pg:pg+12]):
            im=Image.open(f).convert('RGB');k=S/im.width,S/im.height;im=im.resize((S,S));d=ImageDraw.Draw(im)
            for t,g,p,gb,pb,cf in E:
                for b,col in((gb,'lime'),(pb,'red')):
                    if b:d.rectangle([b[0]*k[0],b[1]*k[1],b[2]*k[0],b[3]*k[1]],outline=col,width=3)
                b=pb or gb;s=t+' '+(KO[g] if g is not None else '')+('→'+KO[p] if p is not None and p!=g else '')+(f' {cf:.2f}' if cf else '')
                y=min(max(b[1]*k[1],0),S-24);x=min(max(b[0]*k[0],0),S-170);d.rectangle([x,y,x+d.textlength(s,F)+4,y+23],fill='black');d.text((x+2,y),s,'white',F)
            x,y=q%4*S,q//4*(S+28);sh.paste(im,(x,y+28));d0.text((x+4,y+2),n,'black',F)
        sh.save(f'{out}/오답{pg//12+1:02}.jpg',quality=88)
if __name__=='__main__':main()
