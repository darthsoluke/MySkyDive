// Metric object coordinates keep finish patterns fixed to rigid parts. Texture
// contrast tapers off before a cycle becomes narrower than the ray footprint.
float grainHash(float2 p) {
    float3 a=frac(p.xyx*float3(.1031,.1030,.0973));
    a+=dot(a,a.yzx+33.33);
    return frac((a.x+a.y)*a.z);
}
float grain(float2 p) {
    float2 f=frac(p), q=floor(p);
    f=f*f*(3.-2.*f);
    float a=lerp(grainHash(q),grainHash(q+float2(1,0)),f.x);
    float b=lerp(grainHash(q+float2(0,1)),grainHash(q+1.),f.x);
    return lerp(a,b,f.y)-.5;
}
void finishSurface(inout Hit h,float3 d) {
    float ndv=saturate(-dot(d,h.n));
    float width=max(.002,2.*origin.w*h.t/image.x);
    float footprint=width*rsqrt(max(.09,ndv));
    float fine=1.-smoothstep(.028,.145,footprint);
    float medium=1.-smoothstep(.11,.36,footprint);
    float rim=pow(1.-ndv,3.);
    float3 p=h.local;
    float2 uv=float2(p.x+.427*p.z,p.y-.714*p.z);
    float luma=dot(h.base,float3(.25,.65,.10));
    if(h.layer==1) {
        // Fine orange-peel in the satin clear coat.
        float a=grain(uv*6.8)*fine;
        float b=grain(uv*1.95)*medium;
        h.base*=float3(1.,.998,.985)*(.975+.019*b+.036*a);
        h.rough=lerp(h.rough+.032+.03*b+.065*a,.21,rim);
        h.n=normalize(h.n+.008*float3(a,b,a-b));
        h.metal*=.34;
    } else if(h.layer==2) {
        float s=p.z+.37*p.x+.19*p.y;
        float streak=grain(float2(s*7.,uv.y*.19))*fine;
        float band=grain(float2(s*2.35,uv.x*.23))*medium;
        h.rough+=.056+.092*streak+.083*band;
        h.base*=.94+.13*streak+.096*band;
        h.n=normalize(h.n+float3(.005,.004,.016)*(streak+band));
    } else if(h.layer==3) {
        float2 q=h.pos.xy;
        float mottling=grain(.91*q)*medium;
        float brush=grain(q*float2(5.6,.12))*fine;
        float pits=grain(q*6.4)*fine;
        h.base*=.97+.066*mottling+.065*brush+.125*pits;
        h.rough+=.035+.03*mottling+.06*pits+.04*brush;
        float2 delta=abs(frac((q-float2(36.5,19.5))*.2+.5)-.5)*5.;
        float2 span=max(.012,width*sqrt(1.+d.xy*d.xy/max(.003,d.z*d.z)));
        float2 ink=(1.-smoothstep(.012,.016+span*.83,delta))*min(.9,.05/span);
        float paint=max(ink.x,ink.y);
        h.base+=paint*float3(.11,.149,.168);
        h.rough+=paint*.14;
    } else if(h.layer==4) {
        // Alternating warp and weft, plus wide fibre bundles visible at a distance.
        float2 st=float2(p.x-p.z*.85,p.y+p.z*.4);
        float2 weave=sin(st*float2(27.6,32.4));
        float ridge=weave.x*weave.y*fine;
        float fibre=grain(st*float2(.73,3.9))*medium;
        float nap=grain(st*float2(4.8,.58))*medium;
        h.base*=(.955+.135*ridge+.129*fibre+.081*nap+.31*rim);
        h.base+=float3(.018,.021,.023)*rim;
        h.n=normalize(h.n+.041*float3(ridge+fibre,nap-ridge,fibre-nap));
        h.rough=clamp(.91+.07*fibre,.78,.99);
    } else if(h.layer==6) {
        h.base*=float3(.81,.65,.5);
        h.rough=.14;
    } else if(h.layer==7 || (luma<.052 && h.rough>.25)) {
        float stipple=grain(uv*6.)*fine;
        float pore=grain(uv*2.1)*medium;
        h.base*=1.+.2*stipple+.1*pore+.12*rim;
        if(luma<.084) {
            h.base+=float3(.008,.009,.011);
            h.metal*=.46;
            h.rough=max(.44,h.rough);
        }
        h.rough+=.051+.104*stipple+.075*pore;
        h.n=normalize(h.n+.029*float3(stipple,pore,stipple-pore));
    } else if(h.layer==9) {
        float2 q=h.pos.xy;
        float slurry=grain(q*.039)+.48*grain(q*.26);
        h.base*=1.+slurry*.11;
        h.rough+=.096+.07*slurry;
    }
    h.rough=clamp(h.rough,.072,1.);
}
