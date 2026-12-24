cbuffer Camera : register(b0) {
    float4 origin;   // xyz, horizontal tangent
    float4 right;    // xyz, focus distance
    float4 up;       // xyz, lens radius in cm
    float4 front;
    float4 image;    // width, height, sample index, selected group
    float4 state;    // history reset, motion, frame sequence, exposure
    float4 lamps;
}
RWStructuredBuffer<float4> radiance : register(u0);
RWStructuredBuffer<float4> geometry : register(u1);
RWStructuredBuffer<float4> identity : register(u2);
RWStructuredBuffer<float4> indirect : register(u3);
RWStructuredBuffer<uint> outputPixels : register(u4);
uint pixel(int2 xy) {
    int2 p=clamp(xy,0,int2(image.xy)-1);
    return p.y*uint(image.x)+p.x;
}

RWStructuredBuffer<float4> filtered : register(u5);
RWStructuredBuffer<float4> resolved : register(u6);
