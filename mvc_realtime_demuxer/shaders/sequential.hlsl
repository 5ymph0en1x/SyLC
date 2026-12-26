// From an earlier project of the author (shaders/sequential.hlsl), 2026-12-19; `power` added for HDR pictures.
// One eye's picture on the fast screen, each row with the share of light its refresh
// is worth to the lens that is open: see light_at in shutter/sequential.h.
cbuffer Strip : register(b0) {
    float first;     // at the top of the screen: how far from the middle of the lens's
    float per_row;   // opening the row's light falls, in refreshes; and what a row adds
    float reach;     // from here on, nothing
    float power;     // what a share of light is worth in the number sent to the screen:
                     // 1 for scRGB, which counts light; 1/2.2 for the SDR code
};
Texture2D<float4> picture : register(t0);

float4 VS(uint id : SV_VertexID) : SV_Position {
    const float2 corner = float2((id << 1) & 2, id & 2);
    return float4(corner * float2(2, -2) + float2(-1, 1), 0, 1);
}

float4 PS(float4 at : SV_Position) : SV_Target {
    const float light = saturate(reach - abs(first + at.y * per_row));
    // A share of the light, not of the number sent to the screen.
    return float4(picture.Load(int3(at.xy, 0)).rgb * pow(light, power), 1);
}
