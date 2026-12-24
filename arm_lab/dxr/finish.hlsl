#include "layout.hlsli"
float3 readLight(uint i) { return resolved[i].rgb; }
// Single-frame directional edge resolve. It affects display colour only;
// selection and surface identity always come from the centre ray.
float3 edgeResolve(int2 xy,float3 c) {
    float3 n=readLight(pixel(xy-int2(0,1)));
    float3 s=readLight(pixel(xy+int2(0,1)));
    float3 w=readLight(pixel(xy-int2(1,0)));
    float3 e=readLight(pixel(xy+int2(1,0)));
    float3 y=float3(.26,.62,.12);
    float4 l=float4(dot(n,y),dot(s,y),dot(w,y),dot(e,y));
    float center=dot(c,y);
    float peak=max(max(l.x,l.y),max(l.z,l.w));
    float trough=min(min(l.x,l.y),min(l.z,l.w));
    float contrast=(max(peak,center)-min(trough,center))/(.09+center+peak);
    float edge=smoothstep(.075,.33,contrast);
    float2 change=abs(l.xz-l.yw);
    float blend=(.004+change.y)/(.008+change.x+change.y);
    float3 along=lerp(w+e,n+s,.22+.56*blend)*.5;
    return lerp(c,along,.455*edge);
}
float3 film(float3 c) {
    c=max(0.,c);
    c=saturate(c*(2.51*c+.03)/(c*(2.43*c+.59)+.14));
    return pow(c,1./2.2);
}

[numthreads(8,8,1)]
void main(uint3 threadId : SV_DispatchThreadID){
    int2 xy=threadId.xy;
    if(any(xy>=int2(image.xy)))return;
    uint i=pixel(xy);
    float4 albedo=identity[i],g=geometry[i];
    // Send coverage for every visible group to the UI. Hover and selection
    // can then animate without re-tracing a single ray.
    uint id=uint(albedo.w);
    uint rim=0;
    [unroll]for(int axis=0;axis<4;axis++){
        int2 side=axis==0?int2(1,0):axis==1?int2(-1,0):axis==2?int2(0,1):int2(0,-1);
        if(identity[pixel(xy+side)].w!=albedo.w)rim=3;
        else if(identity[pixel(xy+side*2)].w!=albedo.w)rim=max(rim,2u);
        else if(identity[pixel(xy+side*4)].w!=albedo.w)rim=max(rim,1u);
    }
    float3 halo=0;
    float2 d=float2(.6,.8);
    [unroll]for(int k=0;k<12;k++){
        d=float2(-.73737*d.x-.67549*d.y,.67549*d.x-.73737*d.y);
        halo+=max(0.,readLight(pixel(xy+int2(d*(2.8+k*1.13))))-1.6);
    }
    float3 c=edgeResolve(xy,readLight(i))+halo*.0023;
    // Resolve circle of confusion independently of the illumination history.
    float dist=g.w*dot(normalize(front.xyz+right.xyz*(xy.x-.5*image.x)*2.*origin.w/image.x+
                     up.xyz*(.5*image.y-xy.y)*2.*origin.w/image.x),front.xyz);
    float blur=min(5.5,up.w*abs(1.-right.w/max(dist,1.))*image.x/(2.*origin.w*right.w));
    if(blur>.5){
        float3 lens=0;
        [unroll]for(int k=0;k<28;k++){
            d=float2(-.73737*d.x-.67549*d.y,.67549*d.x-.73737*d.y);
            lens+=readLight(pixel(xy+int2(round(d*blur*sqrt((k+.5)/28.)))));
        }
        c=lerp(c,lens/28.,smoothstep(.5,2.9,blur)*.90);
    }
    float2 edge=(float2(xy)+.5)/image.xy-.5;
    c=film(c*state.w*(1.-.83*dot(edge,edge)));
    c=saturate(c*1.035-.019);
    c+=float3(.009,.015,.026)*(1.-c);

    uint3 rgb=uint3(round(saturate(c)*255.));
    outputPixels[i]=rgb.x|(rgb.y<<8)|(rgb.z<<16)|0xff000000u;
    outputPixels[i+uint(image.x)*uint(image.y)]=id | (rim<<8) | (uint(clamp(round(g.w*10.),0.,65535.))<<16);
}
