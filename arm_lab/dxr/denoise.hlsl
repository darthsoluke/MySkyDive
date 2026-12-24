#include "layout.hlsli"

// Two spatial wavelet passes. No sample from a previous pose is read.
// Surface identity, normal and relative depth prevent silhouettes from bleeding.
#ifndef STRIDE
#define STRIDE 1
#endif
float3 incident(uint i){
#if STRIDE == 1
    return radiance[i].xyz+indirect[i].xyz;
#else
    return filtered[i].xyz;
#endif
}
[numthreads(8,8,1)]
void main(uint3 tid:SV_DispatchThreadID) {
    int2 xy=tid.xy;
    if(any(xy>=int2(image.xy)))return;
    uint i=pixel(xy);
    float4 g=geometry[i],mat=identity[i];
    float3 center=incident(i);
    // Filter estimated illumination, then restore the local material contrast.
    // The lower bound keeps near-black rubber and glass highlights stable.
    float energy=dot(mat.xyz,float3(.23,.68,.09))+.046;
    float3 total=center;
    float sum=1.;
    [unroll]for(int y=-2;y<=2;y++){
        [unroll]for(int x=-2;x<=2;x++){
            if(x==0 && y==0) continue;
            uint j=pixel(xy+int2(x,y)*STRIDE);
            float4 g1=geometry[j],mat1=identity[j];
            if(mat1.w!=mat.w)continue;
            float nd=saturate(dot(g.xyz,g1.xyz));
            float dz=abs(g.w-g1.w)/max(.34,.006*g.w*STRIDE);
            float3 da=abs(mat1.xyz-mat.xyz);
            float agreement=1.-saturate(4.1*(da.x+da.y+da.z));
            float k=exp2(-.367*float(x*x+y*y)-2.*dz*dz);
            float neighborEnergy=dot(mat1.xyz,float3(.23,.68,.09))+.046;
            float3 neighbor=incident(j)*clamp(energy/neighborEnergy,.82,1.2);
#if STRIDE == 3
            float dl=dot(abs(center-neighbor),float3(.25,.65,.10));
            k*=rcp(1.+dl*dl*31.);
#endif
            float w=k*agreement*pow(nd,32.);
            total+=neighbor*w;
            sum+=w;
        }
    }
    float blend=.972;
#if STRIDE == 1
    filtered[i]=float4(lerp(center,total/sum,blend),1);
#else
    resolved[i]=float4(lerp(center,total/sum,blend*.895),1);
#endif
}
