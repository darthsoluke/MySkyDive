#include "layout.hlsli"

struct Vertex {float3 p; float3 n;};
struct Material {float4 color; float4 params;};
RaytracingAccelerationStructure world : register(t0);
StructuredBuffer<Vertex> vertices : register(t1);
StructuredBuffer<uint4> items : register(t2);
StructuredBuffer<Material> palette : register(t3);

static const float PI=3.14159265;
struct Hit {
    float3 pos,n;
    float3 base;
    float t,metal,rough,emit,alpha;
    uint group,layer;
    float3 local;
};
float3 scatter(float3 axis,float2 uv) {
    float3 tx=normalize(cross(abs(axis.z)<.95?float3(0,0,1):float3(1,0,0),axis));
    return axis*sqrt(saturate(1.-dot(uv,uv)))+uv.x*tx+uv.y*cross(axis,tx);
}

Hit intersect(float3 p,float3 d,float t0) {
    RayDesc ray;
    ray.Origin=p; ray.Direction=d; ray.TMin=t0; ray.TMax=1760.;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(world,RAY_FLAG_NONE,255,ray);
    while(q.Proceed()){}
    Hit h=(Hit)0;
    if(q.CommittedStatus()!=COMMITTED_TRIANGLE_HIT) {
        h.t=1800.; h.base=float3(.48,.62,.83); h.emit=1.; h.alpha=1.; h.n=-d;
        return h;
    }
    uint4 obj=items[q.CommittedInstanceID()];
    uint first=obj.y+3*q.CommittedPrimitiveIndex();
    float2 b=q.CommittedTriangleBarycentrics();
    float3 local=vertices[first].n*(1.-b.x-b.y)+vertices[first+1].n*b.x+vertices[first+2].n*b.y;
    h.n=normalize(mul(local,(float3x3)q.CommittedWorldToObject3x4()));
    if(dot(h.n,d)>0.)h.n=-h.n;
    h.t=q.CommittedRayT();
    h.pos=p+d*h.t;
    Material m=palette[obj.z];
    h.base=m.color.rgb;
    h.rough=m.color.a;
    h.metal=m.params.x;
    h.emit=m.params.y;
    h.alpha=m.params.z;
    h.group=obj.w;
    h.local=q.CommittedObjectRayOrigin()+q.CommittedObjectRayDirection()*h.t;
    h.layer=uint(m.params.w);
    if(h.layer==10){
        h.layer=4;
        if(q.CommittedPrimitiveIndex()<uint(m.params.x))h.base=float3(.85,.818,.752);
        h.metal=0.;
    }
    if(h.layer==1 || h.layer==2 || h.layer==7 || h.layer==4){
        float3x4 worldFromObject=q.CommittedObjectToWorld3x4();
        h.local*=float3(length(worldFromObject._11_21_31),length(worldFromObject._12_22_32),length(worldFromObject._13_23_33));
    }
    return h;
}
float visibility(float3 p,float3 target) {
    float3 delta=target-p;
    RayDesc ray;
    ray.Origin=p; ray.Direction=normalize(delta); ray.TMin=.015; ray.TMax=length(delta)-.1;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(world,RAY_FLAG_NONE,255,ray);
    while(q.Proceed()){}
    if(q.CommittedStatus()!=COMMITTED_TRIANGLE_HIT)return 1.;
    return 1.-palette[items[q.CommittedInstanceID()].z].params.z;
}

#include "finishes.hlsli"

float3 direct(Hit h,float3 v,float3 lamp,float3 power,float area,float vis){
    float3 delta=lamp-h.pos;
    float3 l=normalize(delta);
    float3 halfV=normalize(v+l);
    float nv=saturate(dot(h.n,v)),nl=saturate(dot(h.n,l)),nh=saturate(dot(h.n,halfV));
    float a=min(1.,h.rough+area);
    float a2=a*a*a*a;
    float den=(nh*nh*(a2-1.)+1.);
    float D=a2/(PI*den*den);
    float3 f0=lerp(.04,h.base,h.metal);
    float3 F=f0+(1.-f0)*pow(1.-saturate(dot(halfV,v)),5.);
    float k=(a+1.)*(a+1.)*.125;
    float G=.25/(lerp(nl,1.,k)*lerp(nv,1.,k));
    float attenuation=2./(1.+dot(delta,delta)/82000.);
    float3 brdf=(1.-F)*h.base*(1.-h.metal)/PI+F*D*G;
    if(h.layer==1 || h.layer==6) {
        // Dielectric lacquer over diffuse enamel or tinted borosilicate.
        float coat=.022+area*.28;
        float denom=1.+(coat-1.)*nh*nh;
        brdf+=.034*coat/(PI*denom*denom);
    }
    if(h.layer==2) {
        float3 tangent=normalize(cross(h.n,abs(h.n.z)>.9?float3(0,1,0):float3(0,0,1)));
        float s=dot(tangent,halfV);
        brdf+=h.base*exp(-210.*s*s)*pow(nh,13.)*.32;
    }
    return vis*power*attenuation*nl*brdf;
}

// Secondary hits sample the ceiling rails, windows and coloured surfaces in
// the same top-level acceleration structure as primary visibility.
float3 secondary(Hit h) {
    float3 sky=float3(.48,.61,.78)*(.5+.5*h.n.z);
    float3 l=normalize(float3(64,-250,270)-h.pos);
    float3 bounce=(.22+sky+.58*saturate(dot(l,h.n)))*h.base;
    return h.base*h.emit+bounce*(1.-.64*h.metal);
}
float3 softbox(float3 wp,float3 ray,float gloss) {
    float3 intensity=0.;
    if(ray.z>.08){
        float2 xy=wp.xy+ray.xy*(300.-wp.z)/ray.z;
        float rail=abs(frac((xy.y+52.)/171.+.5)-.5)*171.;
        intensity+=float3(2.82,3.37,3.89)*(1.-smoothstep(3.,9.+gloss*32.,rail))
                    *(1.-smoothstep(150.,260.,abs(xy.x-60.)));
    }
    if(ray.y<-.05){
        float2 xz=wp.xz+ray.xz*(-349.-wp.y)/ray.y;
        float edge=max(abs(xz.x-60.)-319.,abs(xz.y-191.)-82.);
        intensity+=float3(1.32,1.82,2.42)*(1.-smoothstep(-14.,16.+gloss*50.,edge));
    }
    if(ray.x<-.05){
        float2 yz=wp.yz+ray.yz*(-200.-wp.x)/ray.x;
        float edge=max(abs(yz.x+107.)-56.,abs(yz.y-165.)-14.);
        intensity+=float3(4.22,2.28,1.14)*(1.-smoothstep(-7.,15.+gloss*20.,edge));
    }
    return intensity;
}

// Interleaved quadrature for two emitters. Every 4x4 footprint spans a full
// set of angles. No frame counter, reprojection or history enters visibility.
float2 aperture(uint2 xy) {
    uint2 bit=xy&1;
    uint2 high=(xy>>1)&1;
    uint k=(bit.x^bit.y)*8+bit.y*4+(high.x^high.y)*2+high.y;
    float r=sqrt((k+.5)/16.);
    float s,c;
    sincos(2.39996323*k,s,c);
    return float2(c,s)*r;
}
float3 sampleLight(Hit h,float3 v,float2 a) {
    float3 key=float3(110,-121,238);
    float3 rim=float3(-103,119,215);
    float3 p=h.pos+h.n*.023;
    float zone=1.-smoothstep(60.,210.,length((p-float3(22,6,100))*float3(1.,.84,1.14)));
    float3 kU=float3(23,17,0), kV=float3(-10,15,24);
    float3 rU=float3(17,16,0), rV=float3(7,-8,29);
    float k=0., r=0.;
    if(dot(h.n,key-p)>0.){
        float3 u=kU*a.x+kV*a.y;
        float3 w=(kV*a.x-kU*a.y)*sqrt((1.-dot(a,a))/dot(a,a));
        k=(visibility(p,key+u)+visibility(p,key-u)+visibility(p,key+w)+visibility(p,key-w))*.25;
    }
    if(dot(h.n,rim-p)>0.){
        float3 u=rU*a.y-rV*a.x;
        r=(visibility(p,rim+u)+visibility(p,rim-u))*.5;
    }
    float3 c=direct(h,v,key,float3(2.38,3.02,3.96),.206,k*(.175+.825*zone))
            +direct(h,v,rim,float3(4.97,2.5,1.056),.178,r*(.116+.884*zone))
            +direct(h,v,float3(210,76,174),float3(.37,.47,.56),.32,.32+zone*.68);
    float4 offset=float4(-221.,-52.,121.,272.)-p.y;
    float4 weights=rcp(1.+offset*offset*.00014);
    c*=.25+.75*dot(lamps,weights)/dot(weights,float4(1.,1.,1.,1.));
    float3 beam=normalize(float3(-.52,-1.,.37));
    float3 target=p+beam*max(1.,p.y+338.)/abs(beam.y);
    float slat=abs(frac((target.z-184.)/11.+.5)-.5);
    float shade=lerp(1.,smoothstep(.052,.24,slat),smoothstep(180.,193.,target.z));
    float window=shade*smoothstep(96.,140.,target.z)*(1.-smoothstep(257.,284.,target.z));
    if(window>0. && dot(h.n,beam)>0.) {
        float day=visibility(p,target+float3(a.x*2.3,0,a.y*2.3));
        c+=direct(h,v,target,float3(3.44,1.86,.92),.153,day*window*(.68*zone+.32));
    }
    float rail=exp(-abs(p.x+241.)*.021)*smoothstep(50.,100.,p.z)*(1.-smoothstep(150.,211.,p.z));
    if(h.layer==4)c+=(.073+h.base*.35)*pow(1.-saturate(dot(h.n,v)),4.)*(.43+.57*k);
    return c+rail*float3(.074,.218,.298)*h.base;
}

[numthreads(8,8,1)]
void main(uint3 threadId : SV_DispatchThreadID) {
    uint2 xy=threadId.xy;
    if(any(xy>=uint2(image.xy)))return;
    uint i=pixel(xy);
    float2 screen=(float2(xy)+.5-image.xy*.5)*(2.*origin.w/image.x);
    float3 dir=normalize(front.xyz+right.xyz*screen.x-up.xyz*screen.y);
    Hit first=intersect(origin.xyz,dir,.65);
    Hit h=first;
    float3 pane=0,transmit=1;
    [loop] for(int layer=0;layer<6 && h.alpha<.99;layer++){
        bool water=h.layer==5;
        float incidence=saturate(-dot(dir,h.n));
        float F0=water?.021:.043;
        float f=F0+(1.-F0)*pow(1.-incidence,5.);
        float3 reflected=reflect(dir,h.n);
        Hit env=intersect(h.pos+h.n*.012,reflected,.009);
        float3 glint=secondary(env)+softbox(h.pos,reflected,.055);
        // Long studio highlights reveal the curvature of thin vessel walls.
        float band=dot(reflected,normalize(float3(.96,-.52,.39)));
        float stripe=smoothstep(.93,.997,band);
        glint+=float3(3.8,4.15,4.52)*stripe*stripe;
        glint+=float3(1.6,1.28,.89)*smoothstep(.715,1.,dot(reflected,normalize(float3(-1.,.4,.66))));
        float3 bend=refract(dir,h.n,water?.751:.664);
        float3 shift=bend*(water?.158:.046);
        Hit next=intersect(h.pos+shift,dir,.005);
        float3 opticalDepth=float3(.022,.01,.007)/max(.23,incidence);
        float3 volume=h.base*.004;
        // Beer-Lambert absorption for the liquid and curved amber wall.
        if(h.layer==6 || water){
            float thickness=clamp(next.t,.05,5.);
            float3 dye=water?float3(.84,.167,.091):float3(.20,.77,1.47);
            opticalDepth=dye*thickness;
            float3 scatterColor=water?float3(.008,.098,.14):float3(.153,.042,.005);
            volume=scatterColor*(1.-exp(-.74*thickness))*(.57+.43*incidence);
        }
        pane+=transmit*(f*glint+volume);
        transmit*=(1.-f)*exp(-opticalDepth);
        h=next;
    }
    float3 c=0,gi=0;
    if(h.emit>0.) c=h.base*h.emit*(h.group!=0?.75:1.);
    else {
        finishSurface(h,dir);
        float3 v=-dir;
        float2 a=aperture(xy);
        c=sampleLight(h,v,a);
        float3 start=h.pos+h.n*.025;
        float3 diffuse=scatter(h.n,float2(-a.y,a.x)*.96);
        Hit env=intersect(start,diffuse,.012);
        float ao=lerp(.12,1.,smoothstep(.05,10.,env.t));
        // Integrate the near hemisphere about a correlated pair of directions
        // on support planes, where contact and cast shadows meet.
        if(h.n.z>.78 && h.t<330. && h.pos.z<128.) {
            float3 second=scatter(h.n,float2(a.y,-a.x)*.96);
            Hit farSide=intersect(start,second,.012);
            ao=.5*(ao+lerp(.12,1.,smoothstep(.05,10.,farSide.t)));
        }
        float3 irradiance=lerp(float3(.062,.074,.091),float3(.174,.209,.285),h.n.z*.5+.5);
        float3 colorBounce=min(secondary(env),1.48);
        gi=h.base*(1.-h.metal)*(irradiance*ao+colorBounce*.118);
        float3 f0=lerp(.039,h.base,h.metal);
        float3 F=f0+(1.-f0)*pow(1.-saturate(dot(h.n,v)),5.);
        float3 axis=reflect(dir,h.n);
        if(h.rough<.605){
            float gloss=1.-smoothstep(.15,.605,h.rough);
            float2 lobe=a*(.27*h.rough*h.rough);
            float3 refl=scatter(axis,lobe);
            Hit spec=intersect(start,refl,.016);
            gi+=F*min(secondary(spec),3.2)*gloss*.91;
            c+=F*softbox(h.pos,axis,h.rough)*gloss*saturate(spec.t/30.);
        }
        gi*=.66+.34*ao;
        c*=.8+.2*ao;
    }
    radiance[i]=float4(min(10.,pane+transmit*c),1.);
    indirect[i]=float4(gi*transmit,h.rough);
    geometry[i]=float4(first.n,first.t);
    identity[i]=float4(h.base,first.group);
}
