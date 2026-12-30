"""사진 폴더에서 굴착기·덤프트럭·휠로더를 찾아 결과를 저장한다.

python predict.py <사진폴더> <출력폴더> [--weights best.pt] [--conf 0.4] [--labels 정답폴더] [--device 0|cpu]
출력: labels/*.txt(YOLO 형식), images/*.jpg(박스 그림), 검출목록.csv, 요약.txt. --labels를 주면 점수도 계산한다.
"""
import argparse,csv,json
from collections import Counter
from pathlib import Path
import numpy as np,torch
from PIL import Image,ImageDraw,ImageFont,ImageOps
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class,box_iou
KO=['굴착기','덤프트럭','휠로더'];COL=['#ff9f1c','#00b4d8','#38b000'];EXT={'.jpg','.jpeg','.png','.bmp','.webp'};H=Path(__file__).parent
def match(p,g,ths):
    """정답 하나에 여러 예측이 걸리면 확신도가 가장 높은 것만 맞힌 것으로 센다(예측은 확신도 내림차순)."""
    ok=np.zeros((len(p),len(ths)),bool)
    if len(p) and len(g):
        I=box_iou(torch.tensor(g[:,1:]).float(),torch.tensor(p[:,:4]).float()).numpy()*(g[:,:1]==p[:,5][None])
        for t,th in enumerate(ths):
            q=np.argwhere(I>=th)
            if len(q):q=q[I[q[:,0],q[:,1]].argsort()[::-1]];q=q[np.unique(q[:,1],return_index=True)[1]];q=q[np.unique(q[:,0],return_index=True)[1]];ok[q[:,1],t]=True
    return ok
def main():
    a=argparse.ArgumentParser();a.add_argument('src');a.add_argument('out');a.add_argument('--weights');a.add_argument('--conf',type=float);a.add_argument('--labels');a.add_argument('--device');a=a.parse_args()
    cfg=json.loads((H/'설정.json').read_text('utf-8')) if (H/'설정.json').exists() else {}
    w=a.weights or str(H/cfg.get('weights','best.pt'));conf=a.conf if a.conf is not None else cfg.get('conf',.4);dev=a.device or ('0' if torch.cuda.is_available() else 'cpu')
    fs=sorted(f for f in Path(a.src).iterdir() if f.suffix.lower() in EXT)
    if not fs:raise SystemExit(f'사진이 없습니다: {a.src}')
    stems=Counter(f.stem for f in fs)
    if max(stems.values())>1:raise SystemExit(f'이름이 같은 사진이 있습니다: {[k for k,v in stems.items() if v>1][:5]}')
    o=Path(a.out)
    if o.exists() and any(o.iterdir()):raise SystemExit(f'출력 폴더가 비어 있지 않습니다: {o}')
    (o/'labels').mkdir(parents=True);(o/'images').mkdir();m=YOLO(w);rows=[];cnt=Counter();none=0;bad=[];T=np.linspace(.5,.95,10);TP=[];P=[];G=[];tp=fp=ng=0
    for i,f in enumerate(fs,1):
        try:im=ImageOps.exif_transpose(Image.open(f)).convert('RGB')
        except Exception as e:bad.append((f.name,str(e)));continue
        b=m.predict(im,conf=.001 if a.labels else conf,iou=.7,imgsz=640,device=dev,verbose=False)[0].boxes;W,Hh=im.size
        p=np.c_[b.xyxyn.cpu().numpy(),b.conf.cpu().numpy(),b.cls.cpu().numpy()].astype(float);p=p[p[:,4].argsort()[::-1]];k=p[p[:,4]>=conf]
        (o/'labels'/(f.stem+'.txt')).write_text('\n'.join(f'{int(c)} {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {x2-x1:.6f} {y2-y1:.6f}' for x1,y1,x2,y2,_,c in k));none+=not len(k)
        d=ImageDraw.Draw(im);z=max(14,W//40)
        try:F=ImageFont.truetype('malgun.ttf',z)
        except OSError:F=ImageFont.load_default()
        for x1,y1,x2,y2,s,c in k:
            c=int(c);cnt[c]+=1;rows.append([f.name,KO[c],round(s,3),round(x1*W),round(y1*Hh),round(x2*W),round(y2*Hh)]);d.rectangle([x1*W,y1*Hh,x2*W,y2*Hh],outline=COL[c],width=max(2,W//200))
            t=f'{KO[c]} {s:.2f}';ty=max(0,y1*Hh-z-4);d.rectangle([x1*W,ty,x1*W+d.textlength(t,F)+6,ty+z+4],fill=COL[c]);d.text((x1*W+3,ty),t,'black',F)
        im.save(o/'images'/(f.stem+'.jpg'),quality=92)
        if a.labels:
            q=Path(a.labels)/(f.stem+'.txt')
            if not q.exists():raise SystemExit(f'정답 파일이 없습니다: {q}')
            g=np.array([list(map(float,l.split())) for l in q.read_text().splitlines() if l.strip()]).reshape(-1,5);g=np.c_[g[:,0],g[:,1]-g[:,3]/2,g[:,2]-g[:,4]/2,g[:,1]+g[:,3]/2,g[:,2]+g[:,4]/2]
            TP.append(match(p,g,T));P.append(p);G.append(g[:,0]);h=match(k,g,[.5]).sum();tp+=h;fp+=len(k)-h;ng+=len(g)
        if i%50==0:print(i,'/',len(fs),flush=True)
    with open(o/'검출목록.csv','w',newline='',encoding='utf-8-sig') as f:c=csv.writer(f);c.writerow(['사진','장비','확신도','x1','y1','x2','y2']);c.writerows(rows)
    s=[f'모델 {Path(w).name}, 확신도 기준 {conf}',f'사진 {len(fs)}장, 검출 {len(rows)}개, 검출이 없는 사진 {none}장']+[f'{KO[c]} {cnt[c]}개' for c in range(3)]
    if bad:s.append(f'열지 못한 사진 {len(bad)}장: {bad}')
    if a.labels:
        P=np.concatenate(P);r=ap_per_class(np.concatenate(TP),P[:,4],P[:,5],np.concatenate(G));ap=r[5]
        s+=[f'mAP50 {ap[:,0].mean():.3f}, mAP50-95 {ap.mean():.3f}',f'확신도 {conf} 기준: 정밀도 {tp/max(1,tp+fp):.3f}, 재현율 {tp/max(1,ng):.3f}, F1 {2*tp/max(1,tp+fp+ng):.3f} (정답 {ng}개 중 {tp}개 맞힘, 틀린 검출 {fp}개)']+[f'{KO[int(c)]} mAP50 {v[0]:.3f}, mAP50-95 {v.mean():.3f}' for c,v in zip(r[6],ap)]
    (o/'요약.txt').write_text('\n'.join(s),'utf-8');print('\n'.join(s))
if __name__=='__main__':main()
