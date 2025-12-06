
// Shared Uniform Structure Definition for TS reference:
// struct Uniforms {
//   viewProjection: mat4x4<f32>, (64 bytes)
//   cameraPos: vec4<f32>,        (16 bytes)
//   targetPos: vec4<f32>,        (16 bytes) -> Params A
//   params: vec4<f32>,           (16 bytes) -> Params B
//   gameState: vec4<f32>,        (16 bytes)
//   paramsC: vec4<f32>,          (16 bytes) -> (strideWidth, armSwing, hipBounce, liftHeight)
// }

// --- COMPUTE SHADER: 4D TRAJECTORY SOLVER (LEG) ---
export const SOLVER_SHADER = `
struct Uniforms {
  viewProjection: mat4x4<f32>,
  cameraPos: vec4<f32>,
  targetPos: vec4<f32>,
  params: vec4<f32>, 
  gameState: vec4<f32>,
  paramsC: vec4<f32>,
};

struct Joint {
  position: vec4<f32>, 
  rotation: vec4<f32>,
};

struct TrajectoryBuffer {
  joints: array<Joint>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> trajectory: TrajectoryBuffer;

const TIME_STEPS: u32 = 128;
// UPDATED STRIDE: 16 joints reserved per frame (even if we only use 4 for the leg)
const JOINTS_PER_FRAME: u32 = 16; 
const L_THIGH: f32 = 0.5;
const L_SHIN: f32 = 0.5;
const PI: f32 = 3.14159;

fn solveTwoBoneIK(rootPos: vec3<f32>, targetPos: vec3<f32>, pole: vec3<f32>) -> array<vec3<f32>, 3> {
  let dir = targetPos - rootPos;
  let dist = length(dir);
  let epsilon = 0.001;
  let len = clamp(dist, epsilon, L_THIGH + L_SHIN - epsilon);
  
  let cosA = (L_THIGH * L_THIGH + len * len - L_SHIN * L_SHIN) / (2.0 * L_THIGH * len);
  let angleA = acos(clamp(cosA, -1.0, 1.0));
  
  let forward = normalize(dir);
  let right = normalize(cross(forward, pole));
  let up = cross(right, forward);
  
  let kneeDir = forward * cos(angleA) + up * sin(angleA);
  let kneePos = rootPos + kneeDir * L_THIGH;
  let anklePos = rootPos + forward * len;
  
  var result: array<vec3<f32>, 3>;
  result[0] = rootPos;
  result[1] = kneePos;
  result[2] = anklePos;
  return result;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
  let t_idx = global_id.x;
  if (t_idx >= TIME_STEPS) { return; }

  let t = f32(t_idx) / f32(TIME_STEPS - 1);
  
  let startPos = vec3<f32>(0.0, 0.0, 0.0);
  let endPos = u.targetPos.xyz;
  let stepHeight = u.params.y;
  
  var footPos = mix(startPos, endPos, t);
  let arc = sin(t * PI); 
  footPos.y += arc * stepHeight;
  
  var hipPos = vec3<f32>(0.0, 1.0, 0.0);
  hipPos.x = mix(0.0, endPos.x * 0.5, t);
  hipPos.z = mix(0.0, endPos.z * 0.5, t);
  hipPos.y -= arc * 0.3; 
  
  let pole = vec3<f32>(0.0, 0.0, 1.0);
  let ikResult = solveTwoBoneIK(hipPos, footPos, pole);
  
  let baseIdx = t_idx * JOINTS_PER_FRAME;
  
  // Clear unused slots logic could be added here, but not strictly necessary
  
  // 0: Root (World Center for reference)
  trajectory.joints[baseIdx + 0].position = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  // 1: Hip
  trajectory.joints[baseIdx + 1].position = vec4<f32>(ikResult[0], 1.0);
  // 2: Knee
  trajectory.joints[baseIdx + 2].position = vec4<f32>(ikResult[1], 1.0);
  // 3: Ankle
  trajectory.joints[baseIdx + 3].position = vec4<f32>(ikResult[2], 1.0);
}
`;

// --- COMPUTE SHADER: BIPED SOLVER (PHYSICS-BASED) ---
export const SOLVER_SHADER_BIPED = `
struct Uniforms {
  viewProjection: mat4x4<f32>,
  cameraPos: vec4<f32>,
  targetPos: vec4<f32>,
  params: vec4<f32>,
  gameState: vec4<f32>,
  paramsC: vec4<f32>, // (strideWidth, armSwing, hipBounce, liftHeight)
};

struct Joint {
  position: vec4<f32>, 
  rotation: vec4<f32>,
};

struct TrajectoryBuffer {
  joints: array<Joint>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> trajectory: TrajectoryBuffer;

const TIME_STEPS: u32 = 128;
const JOINTS_PER_FRAME: u32 = 16;
const PI: f32 = 3.14159;

// --- BIOMECHANICAL CONSTANTS ---
const MASS_TRUNK: f32 = 30.0;
const MASS_LEG: f32 = 10.0; 
const MASS_ARM: f32 = 3.5;  
const LEG_LEN_TOTAL: f32 = 0.96; 

// --- HELPERS ---

fn solveIK(root: vec3<f32>, goal: vec3<f32>, pole: vec3<f32>, len1: f32, len2: f32) -> vec3<f32> {
  let dir = goal - root;
  let dist = length(dir);
  let maxLen = len1 + len2;
  let clampedDist = min(dist, maxLen * 0.999);
  
  let len = max(0.01, clampedDist);
  let cosA = (len1 * len1 + len * len - len2 * len2) / (2.0 * len1 * len);
  let angleA = acos(clamp(cosA, -1.0, 1.0));
  
  let forward = normalize(dir);
  let right = normalize(cross(forward, pole));
  let up = cross(right, forward);
  
  return root + (forward * cos(angleA) + up * sin(angleA)) * len1;
}

fn rotateY(v: vec3<f32>, angle: f32) -> vec3<f32> {
    let c = cos(angle);
    let s = sin(angle);
    return vec3<f32>(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
}

fn rotateZ(v: vec3<f32>, angle: f32) -> vec3<f32> {
    let c = cos(angle);
    let s = sin(angle);
    return vec3<f32>(v.x * c - v.y * s, v.x * s + v.y * c, v.z);
}

fn easeInOutQuad(t: f32) -> f32 {
    return select(2.0 * t * t, 1.0 - pow(-2.0 * t + 2.0, 2.0) / 2.0, t >= 0.5);
}

fn getFootPos(phase: f32, isRight: bool, strideLen: f32, width: f32, liftHeight: f32) -> vec3<f32> {
    let sideMult = select(-1.0, 1.0, isRight);
    let xOffset = width * sideMult;
    var pos = vec3<f32>(xOffset, 0.0, 0.0);
    
    if (phase < 0.5) {
        // SWING PHASE
        let t = phase * 2.0; 
        let smoothT = easeInOutQuad(t);
        pos.z = mix(-strideLen, strideLen, smoothT);
        let gravityParabola = 4.0 * liftHeight * t * (1.0 - t);
        pos.y = gravityParabola;
        if (t > 0.85) { pos.y *= 1.0 - (t - 0.85) * 6.0; }
    } else {
        // STANCE PHASE (Stick to ground)
        let t = (phase - 0.5) * 2.0;
        // Friction fix: Stride moves backward linearly to match forward motion
        pos.z = mix(strideLen, -strideLen, t);
        pos.y = 0.0;
    }
    return pos;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
  let t_idx = global_id.x;
  if (t_idx >= TIME_STEPS) { return; }

  let t_raw = f32(t_idx) / f32(TIME_STEPS - 1);
  let baseIdx = t_idx * JOINTS_PER_FRAME;
  let style = u.targetPos.w; 
  let isGameMode = u.params.w;
  
  // --- 1. BIOMECHANICS & INPUT MAPPING ---
  
  var strideLen = 0.6;
  var footWidth = u.paramsC.x; // Controlled by UI/Gamepad
  var legLength = LEG_LEN_TOTAL; 
  var stepLift = u.paramsC.w; // Controlled by UI
  var gaitFreq = 1.0;
  var armSwingMult = u.paramsC.y;
  
  var intensity = 0.0;
  var isRun = false;

  if (isGameMode > 0.5) {
      // GAME MODE
      intensity = abs(u.targetPos.x); // 0..1 smoothed input

      // Physics Tuning:
      // Walk Speed ~ 1.4 m/s -> Stride 0.8m * 1.75Hz ?? No that's fast.
      // Walk: Stride 1.1m * 1.3Hz = 1.43 m/s.
      // Run: Stride 1.6m * 2.5Hz = 4.0 m/s.
      
      strideLen = mix(0.0, 1.3, smoothstep(0.0, 0.8, intensity)); 
      // Slower frequency for walk to feel heavy/realistic
      gaitFreq = mix(0.0, 2.0, sqrt(intensity));
      
      // Prevent divide by zero if intensity is 0
      if (intensity < 0.01) { gaitFreq = 0.0; strideLen = 0.0; }

      // Adjust dynamic params based on speed
      footWidth = mix(u.paramsC.x, 0.08, intensity); // Narrower at speed
      stepLift = mix(u.paramsC.w, 0.35, intensity * intensity);
      isRun = intensity > 0.6;
      
  } else {
      // STUDIO MODE (Manual Tuning)
      if (style > 0.5 && style < 1.5) { 
          strideLen = 0.9; gaitFreq = 2.0; stepLift = 0.2; isRun = true; footWidth = 0.08;
      } else if (style > 1.5) { 
          strideLen = 0.4; gaitFreq = 0.8; stepLift = 0.1; footWidth = 0.2; legLength = 0.85;
      }
  }

  // Calculate speed for physics (Centripetal, Lean)
  let speed = strideLen * gaitFreq;
  
  // Phase Logic
  let globalT = t_raw * 4.0; 
  let l_phase = fract(globalT);
  let r_phase = fract(globalT + 0.5);

  // --- 2. TRAJECTORY GENERATION ---
  let l_foot = getFootPos(l_phase, false, strideLen, footWidth, stepLift);
  let r_foot = getFootPos(r_phase, true, strideLen, footWidth, stepLift);

  // --- 3. CENTER OF MASS & BALANCE ---
  let stanceWeight = select(0.0, 1.0, l_phase < 0.5); 
  let smoothBal = smoothstep(0.0, 1.0, stanceWeight);
  
  let staticSway = 0.15; 
  let dynamicFactor = clamp(speed * 0.8, 0.0, 1.0); 
  let currentSwayAmp = mix(staticSway, 0.02, dynamicFactor);
  let targetSwayX = mix(l_foot.x, r_foot.x, smoothBal) * (currentSwayAmp / footWidth);
  
  let distBetweenFeet = length(l_foot - r_foot);
  
  // Vertical Dynamics (Bounce & Lift)
  var verticalDisp = -0.05; // Base gravity sag
  
  if (isRun) {
      let runCycle = fract(globalT * 2.0);
      
      // Physics: Spring-Mass bouncing
      // -cos(x) starts at -1 (dip at contact), goes to 1 (peak at flight)
      let bounce = -cos(runCycle * 2.0 * PI); // -1..1
      
      // Amplitude scales with speed and user param
      // We want the 'up' part (bounce > 0) to be significant for lift
      let amp = u.paramsC.z * 0.06 * clamp(speed, 0.8, 2.5);
      
      verticalDisp += bounce * amp;
      
      // Dynamic Lift (Spring rebound) to lift hips higher than standing height
      verticalDisp += 0.08 * clamp(speed - 0.5, 0.0, 1.0);
  }
  
  // Stride geometric drop (Pythagoras)
  // In running, we fly over the spread, so reduce the penalty to keep hips high
  let spreadPenalty = select(0.1, 0.02, isRun);
  
  let hipHeight = legLength + verticalDisp - (distBetweenFeet * spreadPenalty); 
  var hipPos = vec3<f32>(targetSwayX, hipHeight, 0.0);

  // --- 4. ANGULAR MOMENTUM (Torque) ---
  let legDiffZ = l_foot.z - r_foot.z;
  let legTorque = legDiffZ * MASS_LEG;
  let spineCounterTorque = -legTorque * 0.4 / MASS_TRUNK;
  let armCounterTorque = -legTorque * 0.6 / MASS_ARM;
  
  let spineYaw = spineCounterTorque; 
  
  // --- 5. INERTIAL LEAN ---
  var lean = 0.05; 
  lean += speed * speed * 0.05;
  let pushOffPhase = cos(globalT * 2.0 * PI);
  lean += pushOffPhase * 0.02 * speed;
  hipPos.z += lean;

  trajectory.joints[baseIdx + 0].position = vec4<f32>(hipPos, 1.0);

  // --- 6. SPINE KINEMATICS ---
  let spineLen = 0.45;
  var bankAngle = 0.0;
  if (isGameMode < 0.5) { bankAngle = -u.targetPos.x * speed * 0.3; }
  
  var spineOffset = vec3<f32>(0.0, spineLen, 0.0);
  spineOffset = rotateZ(spineOffset, bankAngle);
  spineOffset = rotateY(spineOffset, spineYaw);
  spineOffset.z += lean * 0.5; 
  
  let spinePos = hipPos + spineOffset;
  let headPos = spinePos + vec3<f32>(0.0, 0.25, 0.0);
  
  trajectory.joints[baseIdx + 1].position = vec4<f32>(spinePos, 1.0);
  trajectory.joints[baseIdx + 2].position = vec4<f32>(headPos, 1.0);

  // --- 7. ARMS ---
  let shoulderWidth = 0.2;
  let l_sh_local = vec3<f32>(-shoulderWidth, 0.0, 0.0);
  let r_sh_local = vec3<f32>(shoulderWidth, 0.0, 0.0);
  
  let l_shoulder = spinePos + rotateY(rotateZ(l_sh_local, bankAngle), spineYaw);
  let r_shoulder = spinePos + rotateY(rotateZ(r_sh_local, bankAngle), spineYaw);
  
  trajectory.joints[baseIdx + 3].position = vec4<f32>(l_shoulder, 1.0);
  trajectory.joints[baseIdx + 6].position = vec4<f32>(r_shoulder, 1.0);

  let armSwingZ = armCounterTorque * armSwingMult; // UI Controlled
  let centrifugalOut = speed * 0.1;
  
  var l_hand_target = l_shoulder + vec3<f32>(-centrifugalOut, -0.45, armSwingZ);
  var r_hand_target = r_shoulder + vec3<f32>(centrifugalOut, -0.45, -armSwingZ);

  let maxArmLen = 0.58;
  if (distance(l_hand_target, l_shoulder) > maxArmLen) {
      l_hand_target = l_shoulder + normalize(l_hand_target - l_shoulder) * maxArmLen;
  }
  if (distance(r_hand_target, r_shoulder) > maxArmLen) {
      r_hand_target = r_shoulder + normalize(r_hand_target - r_shoulder) * maxArmLen;
  }

  // --- 8. SOLVE JOINTS ---
  let l_knee_pole = hipPos + vec3<f32>(-0.2, 0.0, 2.0);
  let r_knee_pole = hipPos + vec3<f32>(0.2, 0.0, 2.0);
  let l_elbow_pole = l_shoulder + vec3<f32>(-1.0, -0.5, -1.0);
  let r_elbow_pole = r_shoulder + vec3<f32>(1.0, -0.5, -1.0);
  
  let l_knee = solveIK(hipPos, l_foot, l_knee_pole, 0.48, 0.48);
  let r_knee = solveIK(hipPos, r_foot, r_knee_pole, 0.48, 0.48);
  let l_elbow = solveIK(l_shoulder, l_hand_target, l_elbow_pole, 0.3, 0.3);
  let r_elbow = solveIK(r_shoulder, r_hand_target, r_elbow_pole, 0.3, 0.3);

  trajectory.joints[baseIdx + 9].position = vec4<f32>(hipPos, 1.0);
  trajectory.joints[baseIdx + 12].position = vec4<f32>(hipPos, 1.0);
  trajectory.joints[baseIdx + 10].position = vec4<f32>(l_knee, 1.0);
  trajectory.joints[baseIdx + 11].position = vec4<f32>(l_foot, 1.0);
  trajectory.joints[baseIdx + 13].position = vec4<f32>(r_knee, 1.0);
  trajectory.joints[baseIdx + 14].position = vec4<f32>(r_foot, 1.0);
  trajectory.joints[baseIdx + 4].position = vec4<f32>(l_elbow, 1.0);
  trajectory.joints[baseIdx + 5].position = vec4<f32>(l_hand_target, 1.0);
  trajectory.joints[baseIdx + 7].position = vec4<f32>(r_elbow, 1.0);
  trajectory.joints[baseIdx + 8].position = vec4<f32>(r_hand_target, 1.0);
}
`;

// --- GRID SHADER: INFINITE FLOOR ---
export const GRID_SHADER = `
struct Uniforms {
  viewProjection: mat4x4<f32>,
  cameraPos: vec4<f32>,
  targetPos: vec4<f32>,
  params: vec4<f32>,
  gameState: vec4<f32>,
  paramsC: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: Uniforms;

struct VSOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) v_idx: u32) -> VSOutput {
  var pos = vec2<f32>(0.0);
  if (v_idx == 0u) { pos = vec2<f32>(-1.0, -1.0); }
  else if (v_idx == 1u) { pos = vec2<f32>(1.0, -1.0); }
  else if (v_idx == 2u) { pos = vec2<f32>(-1.0, 1.0); }
  else if (v_idx == 3u) { pos = vec2<f32>(-1.0, 1.0); }
  else if (v_idx == 4u) { pos = vec2<f32>(1.0, -1.0); }
  else if (v_idx == 5u) { pos = vec2<f32>(1.0, 1.0); }

  let worldScale = 100.0; 
  let centerPos = select(vec3<f32>(0.0), u.gameState.xyz, u.gameState.y > -999.0);
  let camXZ = vec3<f32>(u.cameraPos.x, 0.0, u.cameraPos.z);
  let worldPos = vec3<f32>(pos.x * worldScale, 0.0, pos.y * worldScale);
  let finalPos = worldPos + camXZ;

  var out: VSOutput;
  out.position = u.viewProjection * vec4<f32>(finalPos, 1.0);
  out.worldPos = finalPos;
  out.uv = finalPos.xz;
  return out;
}

@fragment
fn fs_main(in: VSOutput) -> @location(0) vec4<f32> {
  let style = u.targetPos.w;
  var strideLen = 0.6;
  if (style > 0.5 && style < 1.5) { strideLen = 0.95; }
  else if (style > 1.5) { strideLen = 0.4; }
  else if (style < 0.1) { strideLen = 0.0; }
  
  let scrollDist = 4.0 * strideLen; 
  let snapScroll = round(scrollDist); 
  
  var coord = in.worldPos.xz;
  let isGameMode = u.params.w;
  let treadmillOffset = u.params.z * snapScroll; 
  if (isGameMode < 0.5) { coord.y += treadmillOffset; }
  
  let grid = abs(fract(coord - 0.5) - 0.5) / fwidth(coord);
  let line = min(grid.x, grid.y);
  let colorVal = 1.0 - min(line, 1.0);
  
  let dist = length(in.worldPos - u.cameraPos.xyz);
  let alpha = max(0.0, 1.0 - dist / 60.0);
  var axisColor = vec3<f32>(0.2, 0.2, 0.3); 
  return vec4<f32>(axisColor * (colorVal + 0.02), alpha * colorVal * 0.5);
}
`;

// --- RENDER SHADER: GHOST TRAJECTORY (LEG) ---
export const RENDER_SHADER = `
struct Uniforms {
  viewProjection: mat4x4<f32>,
  cameraPos: vec4<f32>,
  targetPos: vec4<f32>,
  params: vec4<f32>,
  gameState: vec4<f32>,
  paramsC: vec4<f32>,
};

struct Joint {
  position: vec4<f32>,
  rotation: vec4<f32>,
};

struct TrajectoryBuffer {
  joints: array<Joint>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> trajectory: TrajectoryBuffer;

struct VSOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) v_idx: u32) -> VSOutput {
  let vertsPerBone = 2u;
  let bonesPerFrame = 3u;
  let vertsPerFrame = vertsPerBone * bonesPerFrame;
  let JOINTS_PER_FRAME_STRIDE = 16u; 
  
  let timeStep = v_idx / vertsPerFrame;
  let boneInFrame = (v_idx % vertsPerFrame) / vertsPerBone;
  let vertexInBone = v_idx % vertsPerBone;
  
  let baseIdx = timeStep * JOINTS_PER_FRAME_STRIDE;
  var idxA = 0u; var idxB = 0u;
  if (boneInFrame == 0u) { idxA = 1u; idxB = 2u; } 
  else if (boneInFrame == 1u) { idxA = 2u; idxB = 3u; } 
  else { idxA = 1u; idxB = 3u; } 
  
  let jointIndex = select(idxA, idxB, vertexInBone == 1u);
  let pos = trajectory.joints[baseIdx + jointIndex].position.xyz;
  
  var output: VSOutput;
  output.position = u.viewProjection * vec4<f32>(pos, 1.0);
  
  let t = f32(timeStep) / 128.0;
  let playbackTime = u.params.z;
  let dist = abs(t - playbackTime);
  let colA = vec3<f32>(0.0, 1.0, 1.0); 
  let colB = vec3<f32>(1.0, 0.0, 1.0); 
  let baseColor = mix(colB, colA, t);
  let alpha = max(0.0, 1.0 - dist * 3.0);
  output.color = vec4<f32>(baseColor, alpha * 0.4);
  return output;
}

@fragment
fn fs_main(@location(0) color: vec4<f32>) -> @location(0) vec4<f32> {
  return color;
}
`;

// --- RENDER SHADER: GHOST TRAJECTORY (BIPED) ---
export const RENDER_SHADER_BIPED = `
struct Uniforms {
  viewProjection: mat4x4<f32>,
  cameraPos: vec4<f32>,
  targetPos: vec4<f32>,
  params: vec4<f32>,
  gameState: vec4<f32>,
  paramsC: vec4<f32>,
};
struct Joint { position: vec4<f32>, rotation: vec4<f32>, };
struct TrajectoryBuffer { joints: array<Joint>, };

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> trajectory: TrajectoryBuffer;

struct VSOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) v_idx: u32) -> VSOutput {
  let linesPerFrame = 14u;
  let vertsPerFrame = linesPerFrame * 2u;
  let JOINTS_PER_FRAME_STRIDE = 16u;
  
  let timeStep = v_idx / vertsPerFrame;
  let lineIdx = (v_idx % vertsPerFrame) / 2u;
  let ptIdx = v_idx % 2u;
  
  var i0 = 0u; var i1 = 0u;
  if (lineIdx == 0u) { i0 = 1u; i1 = 2u; }       
  else if (lineIdx == 1u) { i0 = 1u; i1 = 0u; }  
  else if (lineIdx == 2u) { i0 = 0u; i1 = 9u; }  
  else if (lineIdx == 3u) { i0 = 0u; i1 = 12u; } 
  else if (lineIdx == 4u) { i0 = 9u; i1 = 10u; } 
  else if (lineIdx == 5u) { i0 = 10u; i1 = 11u; }
  else if (lineIdx == 6u) { i0 = 12u; i1 = 13u; }
  else if (lineIdx == 7u) { i0 = 13u; i1 = 14u; }
  else if (lineIdx == 8u) { i0 = 1u; i1 = 3u; }  
  else if (lineIdx == 9u) { i0 = 3u; i1 = 4u; }  
  else if (lineIdx == 10u) { i0 = 4u; i1 = 5u; } 
  else if (lineIdx == 11u) { i0 = 1u; i1 = 6u; } 
  else if (lineIdx == 12u) { i0 = 6u; i1 = 7u; } 
  else { i0 = 7u; i1 = 8u; }                     
  
  let jointIndex = select(i0, i1, ptIdx == 1u);
  let baseIdx = timeStep * JOINTS_PER_FRAME_STRIDE;
  var pos = trajectory.joints[baseIdx + jointIndex].position.xyz;

  let yaw = u.gameState.w;
  let c = cos(yaw); let s = sin(yaw);
  let x = pos.x * c + pos.z * s;
  let z = pos.z * c - pos.x * s;
  pos = vec3<f32>(x, pos.y, z) + u.gameState.xyz;

  var output: VSOutput;
  output.position = u.viewProjection * vec4<f32>(pos, 1.0);
  
  let t = f32(timeStep) / 128.0;
  let playbackTime = u.params.z;
  let dist = abs(t - playbackTime);
  let baseColor = mix(vec3<f32>(0.0, 1.0, 0.5), vec3<f32>(0.0, 0.5, 1.0), t);
  let alpha = max(0.0, 0.3 - dist * 1.5); 
  output.color = vec4<f32>(baseColor, alpha);
  return output;
}

@fragment
fn fs_main(@location(0) color: vec4<f32>) -> @location(0) vec4<f32> { return color; }
`;

// --- CHARACTER SHADER: SOLID MESH (LEG) ---
export const CHARACTER_SHADER = `
struct Uniforms {
  viewProjection: mat4x4<f32>,
  cameraPos: vec4<f32>,
  targetPos: vec4<f32>,
  params: vec4<f32>,
  gameState: vec4<f32>,
  paramsC: vec4<f32>,
};

struct Joint {
  position: vec4<f32>,
  rotation: vec4<f32>,
};

struct TrajectoryBuffer {
  joints: array<Joint>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> trajectory: TrajectoryBuffer;

struct VSOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) worldNormal: vec3<f32>,
  @location(1) worldPos: vec3<f32>,
  @location(2) color: vec3<f32>,
};

fn lookAt(eye: vec3<f32>, at: vec3<f32>) -> mat4x4<f32> {
  let z = normalize(at - eye);
  var up = vec3<f32>(0.0, 1.0, 0.0);
  if (abs(dot(z, up)) > 0.99) { up = vec3<f32>(1.0, 0.0, 0.0); }
  let x = normalize(cross(up, z));
  let y = cross(z, x);
  return mat4x4<f32>(
    vec4<f32>(x, 0.0),
    vec4<f32>(y, 0.0),
    vec4<f32>(z, 0.0),
    vec4<f32>(0.0, 0.0, 0.0, 1.0)
  );
}

@vertex
fn vs_main(
  @location(0) position: vec3<f32>, 
  @builtin(instance_index) instance_id: u32
) -> VSOutput {
  let t = u.params.z; 
  let idx = t * 127.0; 
  let i0 = u32(floor(idx));
  let i1 = min(i0 + 1u, 127u);
  let f = fract(idx);
  let base0 = i0 * 16u; 
  let base1 = i1 * 16u;
  
  var joints: array<vec3<f32>, 4>;
  for(var i=0u; i<4u; i++) {
    let p0 = trajectory.joints[base0 + i].position.xyz;
    let p1 = trajectory.joints[base1 + i].position.xyz;
    joints[i] = mix(p0, p1, vec3<f32>(f));
  }
  
  var rotation = mat4x4<f32>(vec4<f32>(1.0,0.0,0.0,0.0), vec4<f32>(0.0,1.0,0.0,0.0), vec4<f32>(0.0,0.0,1.0,0.0), vec4<f32>(0.0,0.0,0.0,1.0));
  var scale = vec3<f32>(1.0);
  var pos = vec3<f32>(0.0);
  var color = vec3<f32>(1.0);
  
  if (instance_id == 0u) { 
    pos = joints[1]; scale = vec3<f32>(0.15); color = vec3<f32>(1.0, 0.5, 0.0); 
  } 
  else if (instance_id == 1u) { 
    pos = joints[2]; scale = vec3<f32>(0.12); color = vec3<f32>(1.0, 0.5, 0.0);
  }
  else if (instance_id == 2u) { 
    pos = joints[3]; scale = vec3<f32>(0.1, 0.1, 0.15); color = vec3<f32>(1.0, 0.5, 0.0);
  }
  else if (instance_id == 3u) { 
    rotation = lookAt(joints[1], joints[2]);
    scale = vec3<f32>(0.06, 0.06, 0.48); 
    pos = (joints[1] + joints[2]) * 0.5; color = vec3<f32>(0.1, 0.1, 0.1); 
  }
  else if (instance_id == 4u) { 
    rotation = lookAt(joints[2], joints[3]);
    scale = vec3<f32>(0.05, 0.05, 0.48);
    pos = (joints[2] + joints[3]) * 0.5; color = vec3<f32>(0.1, 0.1, 0.1);
  }
  else if (instance_id == 5u) { 
    pos = vec3<f32>(0.0, 0.0, 0.0); scale = vec3<f32>(0.25, 0.05, 0.45); color = vec3<f32>(0.3, 0.3, 0.35);
  }
  else if (instance_id == 6u) { 
    let origin = vec3<f32>(0.0, 0.0, 0.0); let hip = joints[1];
    rotation = lookAt(origin, hip);
    let len = 0.8; 
    let dir = normalize(hip - origin);
    pos = origin + dir * (len * 0.5); scale = vec3<f32>(0.08, 0.08, len); color = vec3<f32>(0.2, 0.2, 0.22);
  }
  else if (instance_id == 7u) { 
    let origin = vec3<f32>(0.0, 0.0, 0.0); let hip = joints[1];
    rotation = lookAt(hip, origin);
    let len = 0.8;
    let dir = normalize(origin - hip);
    pos = hip + dir * (len * 0.5); scale = vec3<f32>(0.04, 0.04, len); color = vec3<f32>(0.6, 0.6, 0.65);
  }

  var scaleMat = mat4x4<f32>(vec4<f32>(scale.x,0,0,0), vec4<f32>(0,scale.y,0,0), vec4<f32>(0,0,scale.z,0), vec4<f32>(0,0,0,1));
  let transMat = mat4x4<f32>(vec4<f32>(1,0,0,0), vec4<f32>(0,1,0,0), vec4<f32>(0,0,1,0), vec4<f32>(pos,1));
  let model = transMat * rotation * scaleMat;

  var output: VSOutput;
  output.position = u.viewProjection * model * vec4<f32>(position, 1.0);
  output.worldNormal = normalize((rotation * vec4<f32>(position, 0.0)).xyz);
  output.worldPos = (model * vec4<f32>(position, 1.0)).xyz;
  output.color = color;
  return output;
}

@fragment
fn fs_main(in: VSOutput) -> @location(0) vec4<f32> {
  let V = normalize(u.cameraPos.xyz - in.worldPos);
  let N = normalize(in.worldNormal);
  let lightDir = normalize(vec3<f32>(0.5, 1.0, 0.5));
  let NdotL = max(dot(N, lightDir), 0.0);
  let fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);
  let rimColor = vec3<f32>(0.0, 1.0, 1.0); 
  let diffuse = in.color * (NdotL * 0.5 + 0.1);
  var finalColor = diffuse;
  if (in.color.r < 0.3) { finalColor = diffuse + (rimColor * fresnel * 0.3); } 
  else { finalColor = in.color + (rimColor * fresnel * 0.5); }
  return vec4<f32>(finalColor, 1.0);
}
`;

// --- CHARACTER SHADER: SOLID MESH (BIPED) ---
export const CHARACTER_SHADER_BIPED = `
struct Uniforms {
  viewProjection: mat4x4<f32>,
  cameraPos: vec4<f32>,
  targetPos: vec4<f32>,
  params: vec4<f32>,
  gameState: vec4<f32>,
  paramsC: vec4<f32>,
};

struct Joint { position: vec4<f32>, rotation: vec4<f32>, };
struct TrajectoryBuffer { joints: array<Joint>, };

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> trajectory: TrajectoryBuffer;

struct VSOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) worldNormal: vec3<f32>,
  @location(1) worldPos: vec3<f32>,
  @location(2) color: vec3<f32>,
};

fn lookAt(eye: vec3<f32>, at: vec3<f32>) -> mat4x4<f32> {
  let z = normalize(at - eye);
  var up = vec3<f32>(0.0, 1.0, 0.0);
  if (abs(dot(z, up)) > 0.99) { up = vec3<f32>(1.0, 0.0, 0.0); }
  let x = normalize(cross(up, z));
  let y = cross(z, x);
  return mat4x4<f32>(vec4<f32>(x, 0.0),vec4<f32>(y, 0.0),vec4<f32>(z, 0.0),vec4<f32>(0.0, 0.0, 0.0, 1.0));
}

@vertex
fn vs_main(@location(0) position: vec3<f32>, @builtin(instance_index) id: u32) -> VSOutput {
  // Retrieve animation frame
  let t = u.params.z; 
  let idx = t * 127.0; 
  let i0 = u32(floor(idx));
  let i1 = min(i0 + 1u, 127u);
  let f = fract(idx);
  let base0 = i0 * 16u; 
  let base1 = i1 * 16u;
  
  // -- PALETTE --
  let cBone = vec3<f32>(0.85, 0.85, 0.88); // White Bone
  let cDeepMuscle = vec3<f32>(0.4, 0.05, 0.05); // Dark Red
  let cMuscle = vec3<f32>(0.7, 0.1, 0.1); // Bright Red
  let cTendon = vec3<f32>(0.9, 0.9, 0.9); 
  let cJoint = vec3<f32>(0.2, 0.2, 0.25);

  var jStart = 0u; var jEnd = 0u;
  var scale = vec3<f32>(0.05);
  var color = vec3<f32>(0.8);
  var isBone = false;
  var isMuscle = false;
  var shapeMode = 0u; // 0=None, 1=Sphere, 2=Lightbulb, 3=TaperedCyl
  var muscleOffset = vec3<f32>(0.0);
  
  // Custom attachment points (Virtual Joints)
  var pStartCustom = vec3<f32>(0.0);
  var pEndCustom = vec3<f32>(0.0);
  var useCustom = false;

  // --- LAYER 1: SKELETON (0-600) ---
  if (id < 600u) {
     isBone = true; shapeMode = 3u; color = cBone;
     
     // SPINE (0-40)
     if (id < 40u) {
        // Lumbar (0-10) -> Thoracic (10-30) -> Cervical (30-40)
        // Interpolate 0->1 (Hip->Chest) then 1->2 (Chest->Head)
        if (id < 30u) {
           jStart = 0u; jEnd = 1u;
           let pct = f32(id) / 30.0;
           // Curve spine slightly
           muscleOffset.z = -sin(pct * 3.14) * 0.05;
           scale = vec3<f32>(0.05, 0.04, 0.03);
        } else {
           jStart = 1u; jEnd = 2u;
           scale = vec3<f32>(0.035);
        }
     }
     // RIBS (40-100)
     else if (id < 100u) {
        let ribI = id - 40u;
        jStart = 0u; jEnd = 1u; 
        let pct = f32(ribI) / 60.0;
        let isRight = ribI % 2u == 0u;
        let side = select(-1.0, 1.0, isRight);
        scale = vec3<f32>(0.15 * (1.0-pct*0.5), 0.015, 0.015);
        // Correct ribcage placement: Start at pct 0.3 up to 0.9
        let spineT = 0.3 + pct * 0.6;
        
        // Virtual attachment: Along spine vector
        useCustom = true; // Will compute later based on pct
        // Store 'spineT' in pStartCustom.x temporarily is hacky, but we do full calc later
        // Instead we use the standard interpolation loop but modify pos later?
        // Let's use custom logic below
     }
     // PELVIS (100-140)
     else if (id < 140u) {
        let pI = id - 100u;
        jStart = 0u; jEnd = 0u; // Hip Center
        let isRight = pI % 2u == 0u;
        let side = select(-1.0, 1.0, isRight);
        
        if (pI < 20u) { // Ilium (Blade)
            shapeMode = 2u; 
            scale = vec3<f32>(0.12, 0.15, 0.02);
            muscleOffset = vec3<f32>(side * 0.12, 0.1, 0.0);
        } else { // Ischium/Pubis
            shapeMode = 1u;
            scale = vec3<f32>(0.08, 0.04, 0.08);
            muscleOffset = vec3<f32>(0.0, -0.05, 0.0);
        }
     }
     // LIMB BONES (140-600)
     else {
        let limbI = id - 140u;
        let part = limbI / 40u; // 0=L_Fem, 1=R_Fem, 2=L_Tib, 3=R_Tib, 4=L_Hum, 5=R_Hum...
        
        // Legs
        if (part == 0u) { jStart = 0u; jEnd = 10u; scale = vec3<f32>(0.04, 0.04, 1.0); } // L Femur
        else if (part == 1u) { jStart = 0u; jEnd = 13u; scale = vec3<f32>(0.04, 0.04, 1.0); } // R Femur
        else if (part == 2u) { jStart = 10u; jEnd = 11u; scale = vec3<f32>(0.035, 0.035, 1.0); } // L Tibia
        else if (part == 3u) { jStart = 13u; jEnd = 14u; scale = vec3<f32>(0.035, 0.035, 1.0); } // R Tibia
        // Arms
        else if (part == 4u) { jStart = 3u; jEnd = 4u; scale = vec3<f32>(0.03, 0.03, 1.0); } // L Humerus
        else if (part == 5u) { jStart = 6u; jEnd = 7u; scale = vec3<f32>(0.03, 0.03, 1.0); } // R Humerus
        else if (part == 6u) { jStart = 4u; jEnd = 5u; scale = vec3<f32>(0.025, 0.025, 1.0); } // L Radius
        else if (part == 7u) { jStart = 7u; jEnd = 8u; scale = vec3<f32>(0.025, 0.025, 1.0); } // R Radius
        // Scapula
        else if (part == 8u) { 
           // L Scapula (connect Spine to Shoulder)
           jStart = 1u; jEnd = 3u; useCustom = true;
           scale = vec3<f32>(0.1, 0.12, 0.02);
        } 
        else if (part == 9u) { 
           // R Scapula
           jStart = 1u; jEnd = 6u; useCustom = true;
           scale = vec3<f32>(0.1, 0.12, 0.02);
        }
     }
  }
  
  // --- LAYER 2 & 3: MUSCLES (600-2000) ---
  else {
     let mId = id - 600u;
     isMuscle = true; shapeMode = 2u; color = cMuscle;
     
     // 1. BACK (Traps, Lats, Erector) (0-400)
     if (mId < 400u) {
        let isRight = mId % 2u == 0u;
        let side = select(-1.0, 1.0, isRight);
        let mGroup = mId / 50u;
        
        // Erector Spinae (Columns alongside spine)
        if (mGroup < 2u) {
           jStart = 0u; jEnd = 1u; // Hip->Chest
           scale = vec3<f32>(0.06, 0.06, 0.45);
           muscleOffset = vec3<f32>(side * 0.05, 0.0, -0.06);
           shapeMode = 3u; // Cylindrical
        }
        // Latissimus Dorsi (Spine -> Humerus)
        else if (mGroup < 5u) {
           useCustom = true;
           // Start: Lower Spine (interpolated). End: Upper Humerus
           jStart = 0u; // Spine Ref
           jEnd = select(3u, 6u, isRight); // Shoulder Ref
           
           let fiber = f32(mId % 50u) / 50.0;
           scale = vec3<f32>(0.08, 0.02, 0.4);
           // Fan shape logic handled in pos calcs
        }
        // Trapezius (Neck/MidSpine -> Scapula/Shoulder)
        else {
           useCustom = true;
           jStart = 1u; // Chest/Neck Ref
           jEnd = select(3u, 6u, isRight); // Shoulder
           scale = vec3<f32>(0.06, 0.03, 0.25);
        }
     }
     
     // 2. CHEST / ABS (400-600)
     else if (mId < 600u) {
        let torsoId = mId - 400u;
        let isRight = torsoId % 2u == 0u;
        
        // Pec Major
        if (torsoId < 100u) {
           useCustom = true;
           jStart = 1u; // Sternum
           jEnd = select(3u, 6u, isRight); // Humerus
           scale = vec3<f32>(0.06, 0.04, 0.25);
        }
        // Abs (Rectus Abdominis)
        else {
           jStart = 0u; jEnd = 1u;
           let abRow = f32((torsoId - 100u) / 20u);
           scale = vec3<f32>(0.06, 0.05, 0.04);
           // Stacked blocks
           useCustom = true; // To place specifically
        }
     }
     
     // 3. LEGS (600-1300) -- DENSE
     else if (mId < 1300u) {
        let legId = mId - 600u;
        let isRight = legId % 2u == 0u;
        let side = select(-1.0, 1.0, isRight);
        let sub = legId / 100u;
        
        // Gluteus Maximus (600-800)
        if (sub < 2u) {
            jStart = 0u; jEnd = select(10u, 13u, isRight);
            useCustom = true; // Sacrum -> Femur
            scale = vec3<f32>(0.14, 0.14, 0.25);
            // Lightbulb shape, offset back
        }
        // Quads (800-1000)
        else if (sub < 4u) {
            jStart = 0u; jEnd = select(10u, 13u, isRight);
            scale = vec3<f32>(0.09, 0.09, 0.45);
            // Massive front volume
            muscleOffset = vec3<f32>(0.0, 0.08, 0.0);
        }
        // Hamstrings (1000-1150)
        else if (sub < 5u) {
            jStart = 0u; jEnd = select(10u, 13u, isRight);
            scale = vec3<f32>(0.07, 0.07, 0.45);
            muscleOffset = vec3<f32>(0.0, -0.06, -0.05);
        }
        // Calves (1150-1300)
        else {
            jStart = select(10u, 13u, isRight); jEnd = select(11u, 14u, isRight);
            scale = vec3<f32>(0.06, 0.06, 0.35);
            // High calf belly
            muscleOffset = vec3<f32>(0.0, 0.0, -0.04);
        }
     }
     
     // 4. ARMS (1300-2000)
     else {
        let armId = mId - 1300u;
        let isRight = armId % 2u == 0u;
        let sub = armId / 100u;
        
        // Deltoids (Shoulder Cap)
        if (sub < 2u) {
           jStart = select(3u, 6u, isRight); jEnd = jStart;
           useCustom = true; // Clavicle -> Humerus
           scale = vec3<f32>(0.08, 0.08, 0.18);
        }
        // Biceps
        else if (sub < 4u) {
           jStart = select(3u, 6u, isRight); jEnd = select(4u, 7u, isRight);
           scale = vec3<f32>(0.05, 0.05, 0.25);
           muscleOffset = vec3<f32>(0.0, 0.04, 0.0);
        }
        // Triceps
        else {
           jStart = select(3u, 6u, isRight); jEnd = select(4u, 7u, isRight);
           scale = vec3<f32>(0.05, 0.05, 0.25);
           muscleOffset = vec3<f32>(0.0, -0.04, -0.02);
        }
     }
  }

  // --- RETRIEVE JOINTS ---
  // Access joints directly
  let base0_idx = base0;
  let base1_idx = base1;

  // Need to manually get positions. WGSL arrays in storage buffer:
  let r0_Hip = trajectory.joints[base0 + 1u].position.xyz;
  let r0_Chest = trajectory.joints[base0 + 1u].position.xyz; // Actually Joint 1 is Chest/SpineTop
  let r0_Head = trajectory.joints[base0 + 2u].position.xyz;
  
  let pS_Base = trajectory.joints[base0 + jStart].position.xyz;
  let pS_Next = trajectory.joints[base1 + jStart].position.xyz;
  let pE_Base = trajectory.joints[base0 + jEnd].position.xyz;
  let pE_Next = trajectory.joints[base1 + jEnd].position.xyz;

  // Linear Time Interpolation
  var pS = mix(pS_Base, pS_Next, vec3<f32>(f));
  var pE = mix(pE_Base, pE_Next, vec3<f32>(f));

  // --- CUSTOM ATTACHMENT LOGIC ---
  if (useCustom) {
      let spineBase = mix(trajectory.joints[base0].position.xyz, trajectory.joints[base1].position.xyz, vec3<f32>(f)); // Hip
      let spineTop = mix(trajectory.joints[base0 + 1u].position.xyz, trajectory.joints[base1 + 1u].position.xyz, vec3<f32>(f)); // Chest
      let neck = mix(trajectory.joints[base0 + 2u].position.xyz, trajectory.joints[base1 + 2u].position.xyz, vec3<f32>(f));
      
      // RIBS
      if (id >= 40u && id < 100u) {
          let ribI = id - 40u;
          let pct = f32(ribI) / 60.0;
          let spineT = 0.2 + pct * 0.7; // Normalized height along spine
          pS = mix(spineBase, spineTop, spineT);
          // Curve out
          let isRight = ribI % 2u == 0u;
          let side = select(-1.0, 1.0, isRight);
          let fwd = normalize(cross(vec3<f32>(0.0,1.0,0.0), spineTop - spineBase));
          let right = normalize(cross(spineTop - spineBase, fwd));
          pE = pS + (right * side * 0.15) + (fwd * 0.1); 
          scale.z = 0.2; // Length of rib
      }
      
      // LATS
      if (id >= 600u && id < 850u && (id - 600u) >= 100u && (id-600u) < 250u) { // Rough range check for Lats
          let mId = id - 600u;
          let latPct = f32(mId % 50u) / 50.0;
          // Origin: Spine (Low to Mid)
          let spineH = latPct * 0.6; 
          pS = mix(spineBase, spineTop, spineH);
          // Insertion: Humerus (Upper)
          let humerus = pE; // Already set to Shoulder Jt
          let armVec = normalize(mix(trajectory.joints[base0+4u].position.xyz, trajectory.joints[base1+4u].position.xyz, vec3<f32>(f)) - humerus);
          pE = humerus + armVec * 0.1; // Insert slightly down arm
      }
      
      // GLUTES
      if (id >= 1200u && id < 1400u) {
          // Origin: Sacrum (Back of Hip)
          pS = spineBase + vec3<f32>(0.0, 0.05, -0.05);
          // Insertion: Femur Upper (Trochanter)
          pE = pE + vec3<f32>(0.0, -0.1, 0.0);
      }
      
      // ABS
      if (id >= 500u && id < 600u) {
         let row = f32((id - 500u) / 20u);
         let h = row / 5.0;
         pS = mix(spineBase, spineTop, h);
         pE = pS + vec3<f32>(0.0, 0.05, 0.12); // Push out forward
         scale.z = 0.01;
      }
  }

  // --- COMPUTE ROTATION ---
  var pos = (pS + pE) * 0.5;
  var rotation = mat4x4<f32>(vec4<f32>(1,0,0,0),vec4<f32>(0,1,0,0),vec4<f32>(0,0,1,0),vec4<f32>(0,0,0,1));
  
  if (length(pE - pS) > 0.001) {
      if (!useCustom && !isBone) { 
         // Standard muscle between joints: stretch to fit
         scale.z = length(pE - pS);
      }
      rotation = lookAt(pS, pE);
  }
  
  // --- ORGANIC SHAPING ---
  var localPos = position;
  
  if (shapeMode == 1u) { // Sphere
      localPos = normalize(localPos) * 0.5;
  }
  else if (shapeMode == 2u) { // Lightbulb/Teardrop
      let zNorm = localPos.z + 0.5; 
      let bulge = sin(zNorm * 3.14);
      // Asymmetry for aesthetic muscle bellies (Start thick, end thin)
      let taper = smoothstep(1.0, 0.0, zNorm) * 0.6 + 0.4;
      localPos.x *= (bulge * taper + 0.2);
      localPos.y *= (bulge * taper + 0.2);
  }
  else if (shapeMode == 3u) { // Bone/Cyl
      let xy = normalize(localPos.xy);
      localPos.x = xy.x * 0.5;
      localPos.y = xy.y * 0.5;
      // Epiphysis Flare
      if (abs(localPos.z) > 0.4) {
          localPos.x *= 1.5; localPos.y *= 1.5;
      }
  }

  // --- WORLD TRANSFORM ---
  let yaw = u.gameState.w;
  let c = cos(yaw); let s = sin(yaw);
  let rx = pos.x * c + pos.z * s;
  let rz = pos.z * c - pos.x * s;
  pos = vec3<f32>(rx, pos.y, rz) + u.gameState.xyz;
  
  let rotY = mat4x4<f32>(vec4<f32>(c, 0, -s, 0), vec4<f32>(0, 1, 0, 0), vec4<f32>(s, 0, c, 0), vec4<f32>(0, 0, 0, 1));

  var scaleMat = mat4x4<f32>(vec4<f32>(scale.x,0,0,0), vec4<f32>(0,scale.y,0,0), vec4<f32>(0,0,scale.z,0), vec4<f32>(0,0,0,1));
  
  if (length(muscleOffset) > 0.0) {
      let transOffset = mat4x4<f32>(vec4<f32>(1,0,0,0), vec4<f32>(0,1,0,0), vec4<f32>(0,0,1,0), vec4<f32>(muscleOffset,1));
      scaleMat = transOffset * scaleMat; 
  }

  let transMat = mat4x4<f32>(vec4<f32>(1,0,0,0), vec4<f32>(0,1,0,0), vec4<f32>(0,0,1,0), vec4<f32>(pos,1));
  let model = transMat * rotY * rotation * scaleMat;

  var output: VSOutput;
  output.position = u.viewProjection * model * vec4<f32>(localPos, 1.0);
  output.worldNormal = normalize((rotY * rotation * vec4<f32>(localPos, 0.0)).xyz);
  output.worldPos = (model * vec4<f32>(localPos, 1.0)).xyz;
  output.color = color;
  return output;
}

@fragment
fn fs_main(in: VSOutput) -> @location(0) vec4<f32> {
  let V = normalize(u.cameraPos.xyz - in.worldPos);
  let N = normalize(in.worldNormal);
  let lightDir = normalize(vec3<f32>(0.5, 1.0, 0.5));
  let NdotL = max(dot(N, lightDir), 0.0);
  let fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);
  let rimColor = vec3<f32>(0.0, 1.0, 1.0); 
  let diffuse = in.color * (NdotL * 0.5 + 0.1);
  var finalColor = diffuse;
  if (in.color.r < 0.3) { finalColor = diffuse + (rimColor * fresnel * 0.3); } 
  else { finalColor = in.color + (rimColor * fresnel * 0.5); }
  return vec4<f32>(finalColor, 1.0);
}
`
    