#version 450 core

layout(location = 0) in vec2 in_uv;
layout(location = 1) in vec3 in_world_normal;
layout(location = 2) in vec3 in_world_pos;
layout(location = 3) in vec4 in_shadow_position;
layout(set = 0, binding = 3) uniform sampler2DShadow shadow_texture;

layout(location = 0) out vec4 out_color;

layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4 view_projection;
    mat4 shadow_projection;
    vec4 camera_position;
    vec4 light_direction;
    vec4 light_color;
    vec4 ambient;
    int point_light_count;
    int spot_light_count;
    int _pad5;
    int _pad6;
} scene;

layout(std140, set = 1, binding = 0) uniform ModelUniforms {
    mat4 model;
    vec3 albedo;
    vec3 specular;
    float shininess;
} model_data;

struct PointLight {
    vec4 position;
    vec4 color;
};

layout(std430, set = 0, binding = 1) readonly buffer PointLights {
    PointLight point_lights[];
};

struct SpotLight {
    vec4 position;
    vec4 color;
    vec4 direction;
    float inner_angle;
    float outer_angle;
    float range;
    float _pad;
};

layout(std430, set = 0, binding = 2) readonly buffer SpotLights {
    SpotLight spot_lights[];
};

layout(set = 1, binding = 1) uniform sampler2D albedo_map;
layout(set = 1, binding = 2) uniform sampler2D specular_map;
layout(set = 1, binding = 3) uniform sampler2D emissive_map;
layout(push_constant) uniform SampleOptions {
    int enabled;
    float time;
    int drawCoverage;
    float amplitude;
    int shadowMode;
} effect;

vec3 surface_color;
vec3 surface_specular;

vec3 blinn_phong(vec3 N, vec3 V, vec3 L, vec3 light_color, float attenuation) {
    vec3 H = normalize(L + V);
    float NdotL = max(dot(N, L), 0.0);
    float NdotH = max(dot(N, H), 0.0);

    vec3 diffuse = surface_color * NdotL * light_color;
    vec3 spec = surface_specular * step(0.00001, NdotL) * pow(NdotH, model_data.shininess) * light_color;
    return (diffuse + spec) * attenuation;
}

vec3 shade_directional(vec3 N, vec3 V) {
    vec3 L = normalize(-scene.light_direction.xyz);
    return blinn_phong(N, V, L, scene.light_color.rgb, 1.0);
}

vec3 shade_point(vec3 N, vec3 V, vec3 world_pos, PointLight light) {
    vec3 to_light = light.position.xyz - world_pos;
    float dist = length(to_light);
    vec3 L = to_light / max(dist, 0.0001);
    float attenuation = 1.0 / max(dist * dist, 0.0001);
    return blinn_phong(N, V, L, light.color.rgb, attenuation);
}

vec3 shade_spot(vec3 N, vec3 V, vec3 world_pos, SpotLight light) {
    vec3 to_light = light.position.xyz - world_pos;
    float dist = length(to_light);
    vec3 L = to_light / max(dist, 0.0001);

    if (dist >= light.range || length(light.direction.xyz) < 0.0001) return vec3(0.0);
    vec3 spot_dir = normalize(light.direction.xyz);
    float cos_theta = dot(-L, spot_dir);
    float spot_factor = smoothstep(light.outer_angle, light.inner_angle, cos_theta);

    float attenuation = 1.0 / max(dist * dist, 0.0001);
    return blinn_phong(N, V, L, light.color.rgb, attenuation * spot_factor * (1.0 - smoothstep(0.0, light.range, dist)));
}

void main() {
    vec3 N = normalize(in_world_normal);
    vec3 V = normalize(scene.camera_position.xyz - in_world_pos);

    vec2 uv = in_uv;
    if (effect.enabled != 0) {
        // Вращение и пульсация относительно центра грани.
        float t = effect.time;
        vec2 delta = in_uv - vec2(0.5);
        float angle = 0.65 * sin(1.6 * t);
        float zoom = 1.0 + 0.30 * sin(2.2 * t);
        float c = cos(angle);
        float s = sin(angle);
        vec2 rotated = mat2(c, s, -s, c) * delta / zoom;
        vec2 wave = vec2(sin(10.0 * rotated.y + 2.4 * t),
                         cos(8.0 * rotated.x - 1.7 * t));
        uv = vec2(0.5) + rotated + effect.amplitude * wave;
        vec3 base = texture(albedo_map, uv).rgb;
        // Вторая выборка модулирует яркость, не накладывая второй рисунок.
        vec2 detailUV = vec2(0.5) + 1.4 * rotated - effect.amplitude * wave;
        vec3 neighbour = texture(albedo_map, detailUV).rgb;
        float brightness = dot(neighbour, vec3(0.299, 0.587, 0.114));
        float crest = 0.5 + 0.5 * sin(12.0 * (uv.x + uv.y) - 3.0 * t);
        surface_color = base * (0.78 + crest * (0.32 + 0.45 * brightness));
    } else {
        surface_color = texture(albedo_map, uv).rgb;
    }
    surface_color *= model_data.albedo;
    surface_specular = model_data.specular * texture(specular_map, uv).rgb;
    vec3 color = scene.ambient.rgb * surface_color;
    // Vulkan depth is already in [0,1]. Only X and Y need remapping.
    vec3 shadow_position = in_shadow_position.xyz / in_shadow_position.w;
    shadow_position.xy = shadow_position.xy * 0.5 + 0.5;
    float visibility = texture(shadow_texture, shadow_position);
    // За пределами ортографической проекции информации о тени нет.
    if (any(lessThan(shadow_position, vec3(0.0))) ||
        any(greaterThan(shadow_position, vec3(1.0))) || effect.shadowMode == 2)
        visibility = 1.0;
    color += visibility * shade_directional(N, V);

    for (int i = 0; i < scene.point_light_count; ++i) {
        color += shade_point(N, V, in_world_pos, point_lights[i]);
    }

    for (int i = 0; i < scene.spot_light_count; ++i) {
        color += shade_spot(N, V, in_world_pos, spot_lights[i]);
    }

    color += texture(emissive_map, uv).rgb;
    // Белый — солнце видно, чёрный — перекрыто. Сетка остаётся доступна.
    if (effect.shadowMode == 1) color = vec3(visibility);
    // Сетка в координатах солнца показывает реальную границу карты на полу.
    if (effect.drawCoverage != 0) {
        vec2 cell = shadow_position.xy * 12.0;
        vec2 distanceToLine = abs(fract(cell + 0.5) - 0.5) / max(fwidth(cell), vec2(0.0001));
        float grid = 1.0 - smoothstep(0.4, 1.4, min(distanceToLine.x, distanceToLine.y));
        vec2 edge = abs(shadow_position.xy - 0.5);
        float radius = max(edge.x, edge.y);
        if (radius > 0.5) color *= 0.45;
        else if (radius > 0.493) color = vec3(1.0, 0.55, 0.05);
        else color = mix(color, vec3(0.0, 0.68, 0.93), 0.08 + 0.6 * grid);
    }
    out_color = vec4(color, 1.0);
}
