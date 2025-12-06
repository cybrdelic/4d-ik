
import { SolverParams, RenderOptions, GameState } from '../types';
import { 
  SOLVER_SHADER, RENDER_SHADER, CHARACTER_SHADER, GRID_SHADER,
  SOLVER_SHADER_BIPED, RENDER_SHADER_BIPED, CHARACTER_SHADER_BIPED
} from './shaders';
import { mat4, vec3, Mat4, Vec3 } from './math';

// --- WebGPU Type Definitions (Polyfill) ---
declare global {
  interface Navigator {
    gpu: GPU;
  }
}

interface GPU {
  requestAdapter(): Promise<GPUAdapter | null>;
  getPreferredCanvasFormat(): GPUTextureFormat;
}

interface GPUAdapter {
  requestDevice(): Promise<GPUDevice>;
}

interface GPUDevice {
  createBuffer(descriptor: any): GPUBuffer;
  createShaderModule(descriptor: { code: string }): GPUShaderModule;
  createBindGroupLayout(descriptor: any): GPUBindGroupLayout;
  createPipelineLayout(descriptor: any): GPUPipelineLayout;
  createComputePipeline(descriptor: any): GPUComputePipeline;
  createRenderPipeline(descriptor: any): GPURenderPipeline;
  createBindGroup(descriptor: any): GPUBindGroup;
  createTexture(descriptor: any): GPUTexture;
  createCommandEncoder(descriptor?: any): GPUCommandEncoder;
  queue: GPUQueue;
}

interface GPUCanvasContext {
  configure(config: any): void;
  getCurrentTexture(): GPUTexture;
}

interface GPUBuffer {}
interface GPUShaderModule {}
interface GPUBindGroupLayout {}
interface GPUPipelineLayout {}
interface GPUComputePipeline {}
interface GPURenderPipeline {}
interface GPUBindGroup {}
interface GPUTexture {
  createView(descriptor?: any): GPUTextureView;
  destroy(): void;
}
interface GPUTextureView {}
interface GPUQueue {
  writeBuffer(buffer: GPUBuffer, offset: number, data: BufferSource, dataOffset?: number, size?: number): void;
  submit(commandBuffers: any[]): void;
}
interface GPUCommandEncoder {
  beginComputePass(descriptor?: any): GPUComputePassEncoder;
  beginRenderPass(descriptor: any): GPURenderPassEncoder;
  finish(): GPUCommandBuffer;
}
interface GPUCommandBuffer {}
interface GPUComputePassEncoder {
  setPipeline(pipeline: GPUComputePipeline): void;
  setBindGroup(index: number, bindGroup: GPUBindGroup): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}
interface GPURenderPassEncoder {
  setPipeline(pipeline: GPURenderPipeline): void;
  setBindGroup(index: number, bindGroup: GPUBindGroup): void;
  setVertexBuffer(slot: number, buffer: GPUBuffer): void;
  draw(vertexCount: number, instanceCount?: number, firstVertex?: number, firstInstance?: number): void;
  end(): void;
}

declare const GPUBufferUsage: {
  UNIFORM: number;
  STORAGE: number;
  VERTEX: number;
  COPY_DST: number;
};
declare const GPUShaderStage: {
  COMPUTE: number;
  VERTEX: number;
  FRAGMENT: number;
};
declare const GPUTextureUsage: {
  RENDER_ATTACHMENT: number;
};

type GPUTextureFormat = string;

export interface CameraState {
  theta: number;
  phi: number;
  radius: number;
}

export interface EngineContext {
  device: GPUDevice;
  context: GPUCanvasContext;
  
  // Leg Mode Pipelines
  pipeline: GPUComputePipeline;
  renderPipeline: GPURenderPipeline;
  characterPipeline: GPURenderPipeline; 
  
  // Biped Mode Pipelines
  solverBipedPipeline: GPUComputePipeline;
  renderBipedPipeline: GPURenderPipeline;
  characterBipedPipeline: GPURenderPipeline;
  
  gridPipeline: GPURenderPipeline;
  uniformBuffer: GPUBuffer;
  trajectoryBuffer: GPUBuffer;
  cubeVertexBuffer: GPUBuffer;
  bindGroup: GPUBindGroup;
  renderBindGroup: GPUBindGroup;
  depthTexture: GPUTexture;
  presentationFormat: GPUTextureFormat;
  canvas: HTMLCanvasElement;
}

// Config
const TIME_STEPS = 128;
const JOINTS_PER_SKELETON = 16; 
const FLOATS_PER_JOINT = 8;
const BUFFER_SIZE = TIME_STEPS * JOINTS_PER_SKELETON * FLOATS_PER_JOINT * 4;

// Simple Cube Geometry
const CUBE_VERTICES = new Float32Array([
  // Front
  -0.5, -0.5,  0.5,   0.5, -0.5,  0.5,   0.5,  0.5,  0.5,
  -0.5, -0.5,  0.5,   0.5,  0.5,  0.5,  -0.5,  0.5,  0.5,
  // Back
  -0.5, -0.5, -0.5,  -0.5,  0.5, -0.5,   0.5,  0.5, -0.5,
  -0.5, -0.5, -0.5,   0.5,  0.5, -0.5,   0.5, -0.5, -0.5,
  // Top
  -0.5,  0.5, -0.5,  -0.5,  0.5,  0.5,   0.5,  0.5,  0.5,
  -0.5,  0.5, -0.5,   0.5,  0.5,  0.5,   0.5,  0.5, -0.5,
  // Bottom
  -0.5, -0.5, -0.5,   0.5, -0.5, -0.5,   0.5, -0.5,  0.5,
  -0.5, -0.5, -0.5,   0.5, -0.5,  0.5,  -0.5, -0.5,  0.5,
  // Right
   0.5, -0.5, -0.5,   0.5,  0.5, -0.5,   0.5,  0.5,  0.5,
   0.5, -0.5, -0.5,   0.5,  0.5,  0.5,   0.5, -0.5,  0.5,
  // Left
  -0.5, -0.5, -0.5,  -0.5, -0.5,  0.5,  -0.5,  0.5,  0.5,
  -0.5, -0.5, -0.5,  -0.5,  0.5,  0.5,  -0.5,  0.5, -0.5,
]);

export async function initWebGPU(canvas: HTMLCanvasElement): Promise<EngineContext> {
  if (!navigator.gpu) {
    throw new Error("WebGPU not supported");
  }

  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error("No adapter found");

  const device = await adapter.requestDevice();
  const context = canvas.getContext("webgpu") as unknown as GPUCanvasContext;
  const presentationFormat = navigator.gpu.getPreferredCanvasFormat();

  context.configure({
    device,
    format: presentationFormat,
    alphaMode: "premultiplied",
  });

  // --- 1. Buffers ---
  const uniformBufferSize = 256; 
  const uniformBuffer = device.createBuffer({
    size: uniformBufferSize,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  const trajectoryBuffer = device.createBuffer({
    size: BUFFER_SIZE,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX,
  });

  const cubeVertexBuffer = device.createBuffer({
    size: CUBE_VERTICES.byteLength,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(cubeVertexBuffer, 0, CUBE_VERTICES);

  // --- 2. Compute Pipelines ---
  
  const computeBindGroupLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
    ]
  });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [computeBindGroupLayout] });
  const bindGroup = device.createBindGroup({
    layout: computeBindGroupLayout,
    entries: [
      { binding: 0, resource: { buffer: uniformBuffer } },
      { binding: 1, resource: { buffer: trajectoryBuffer } },
    ],
  });

  // LEG SOLVER
  const solverModule = device.createShaderModule({ code: SOLVER_SHADER });
  const pipeline = device.createComputePipeline({
    layout: pipelineLayout,
    compute: { module: solverModule, entryPoint: "main" },
  });

  // BIPED SOLVER
  const solverBipedModule = device.createShaderModule({ code: SOLVER_SHADER_BIPED });
  const solverBipedPipeline = device.createComputePipeline({
    layout: pipelineLayout,
    compute: { module: solverBipedModule, entryPoint: "main" },
  });


  // --- 3. Render Pipelines ---
  
  const renderBindGroupLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
      { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
    ]
  });
  const renderBindGroup = device.createBindGroup({
    layout: renderBindGroupLayout,
    entries: [
      { binding: 0, resource: { buffer: uniformBuffer } },
      { binding: 1, resource: { buffer: trajectoryBuffer } },
    ],
  });
  const renderPipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [renderBindGroupLayout] });

  // Depth Texture
  const depthTexture = device.createTexture({
    size: [canvas.width, canvas.height],
    format: 'depth24plus',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });

  // A. LEG Pipelines
  const renderModule = device.createShaderModule({ code: RENDER_SHADER });
  const renderPipeline = device.createRenderPipeline({
    layout: renderPipelineLayout,
    vertex: { module: renderModule, entryPoint: "vs_main" },
    fragment: {
      module: renderModule,
      entryPoint: "fs_main",
      targets: [{ 
        format: presentationFormat,
        blend: { color: { srcFactor: 'src-alpha', dstFactor: 'one', operation: 'add'}, alpha: { srcFactor: 'src-alpha', dstFactor: 'one', operation: 'add'} }
      }],
    },
    depthStencil: { depthWriteEnabled: false, depthCompare: 'always', format: 'depth24plus' },
    primitive: { topology: "line-list" },
  });

  const charModule = device.createShaderModule({ code: CHARACTER_SHADER });
  const characterPipeline = device.createRenderPipeline({
    layout: renderPipelineLayout,
    vertex: {
      module: charModule,
      entryPoint: "vs_main",
      buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] }]
    },
    fragment: {
      module: charModule,
      entryPoint: "fs_main",
      targets: [{ 
        format: presentationFormat,
        blend: { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } }
      }],
    },
    depthStencil: { depthWriteEnabled: true, depthCompare: 'less', format: 'depth24plus' },
    primitive: { topology: "triangle-list", cullMode: 'back' },
  });

  // B. BIPED Pipelines
  const renderBipedModule = device.createShaderModule({ code: RENDER_SHADER_BIPED });
  const renderBipedPipeline = device.createRenderPipeline({
    layout: renderPipelineLayout,
    vertex: { module: renderBipedModule, entryPoint: "vs_main" },
    fragment: {
      module: renderBipedModule,
      entryPoint: "fs_main",
      targets: [{ 
        format: presentationFormat,
        blend: { color: { srcFactor: 'src-alpha', dstFactor: 'one', operation: 'add'}, alpha: { srcFactor: 'src-alpha', dstFactor: 'one', operation: 'add'} }
      }],
    },
    depthStencil: { depthWriteEnabled: false, depthCompare: 'always', format: 'depth24plus' },
    primitive: { topology: "line-list" },
  });

  const charBipedModule = device.createShaderModule({ code: CHARACTER_SHADER_BIPED });
  const characterBipedPipeline = device.createRenderPipeline({
    layout: renderPipelineLayout,
    vertex: {
      module: charBipedModule,
      entryPoint: "vs_main",
      buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] }]
    },
    fragment: {
      module: charBipedModule,
      entryPoint: "fs_main",
      targets: [{ 
        format: presentationFormat,
        blend: { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } }
      }],
    },
    depthStencil: { depthWriteEnabled: true, depthCompare: 'less', format: 'depth24plus' },
    primitive: { topology: "triangle-list", cullMode: 'back' },
  });

  // C. Grid Pipeline
  const gridModule = device.createShaderModule({ code: GRID_SHADER });
  const gridPipeline = device.createRenderPipeline({
    layout: renderPipelineLayout,
    vertex: { module: gridModule, entryPoint: "vs_main" },
    fragment: {
      module: gridModule,
      entryPoint: "fs_main",
      targets: [{
        format: presentationFormat,
        blend: { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } }
      }]
    },
    depthStencil: { depthWriteEnabled: false, depthCompare: 'less', format: 'depth24plus' },
    primitive: { topology: "triangle-list" },
  });

  return {
    device, context,
    pipeline, renderPipeline, characterPipeline, 
    solverBipedPipeline, renderBipedPipeline, characterBipedPipeline,
    gridPipeline, uniformBuffer, trajectoryBuffer, cubeVertexBuffer, bindGroup, renderBindGroup, depthTexture, presentationFormat, canvas,
  };
}

export function resize(engine: EngineContext, width: number, height: number) {
  const { device, canvas, context, presentationFormat } = engine;
  canvas.width = width;
  canvas.height = height;
  context.configure({ device, format: presentationFormat, alphaMode: "premultiplied" });
  if (engine.depthTexture) engine.depthTexture.destroy();
  engine.depthTexture = device.createTexture({
    size: [width, height],
    format: 'depth24plus',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });
}

const projMat = mat4.create();
const viewMat = mat4.create();
const viewProjMat = mat4.create();
const cameraPos = vec3.create();
const target = vec3.create(0, 0.5, 0);
const up = vec3.create(0, 1, 0);

export function runFrame(
  engine: EngineContext, 
  params: SolverParams, 
  camera: CameraState,
  options: RenderOptions,
  gameState: GameState 
) {
  const { 
    device, context, 
    pipeline, renderPipeline, characterPipeline, 
    solverBipedPipeline, renderBipedPipeline, characterBipedPipeline,
    gridPipeline, uniformBuffer, bindGroup, renderBindGroup, depthTexture, cubeVertexBuffer, canvas 
  } = engine;

  const aspect = canvas.width / canvas.height;
  mat4.perspective(projMat, Math.PI / 4, aspect, 0.1, 100.0);
  
  if (options.workspaceMode === 'game') {
     const r = 3.5;
     const yOff = 1.2;
     const cx = r * Math.sin(gameState.yaw) * Math.cos(gameState.pitch);
     const cz = r * Math.cos(gameState.yaw) * Math.cos(gameState.pitch);
     const cy = r * Math.sin(gameState.pitch);
     
     cameraPos[0] = gameState.position[0] - cx;
     cameraPos[1] = gameState.position[1] + cy + yOff;
     cameraPos[2] = gameState.position[2] - cz;
     
     target[0] = gameState.position[0];
     target[1] = gameState.position[1] + 1.0; 
     target[2] = gameState.position[2];
     
  } else {
     const r = camera.radius;
     cameraPos[0] = r * Math.sin(camera.theta) * Math.cos(camera.phi);
     cameraPos[1] = r * Math.sin(camera.phi);
     cameraPos[2] = r * Math.cos(camera.theta) * Math.cos(camera.phi);
     target[0] = 0; target[1] = 0.5; target[2] = 0;
  }
  
  mat4.lookAt(viewMat, cameraPos, target, up);
  mat4.multiply(viewProjMat, projMat, viewMat);

  // 1. Update Uniforms
  const uniformData = new Float32Array(64); 
  uniformData.set(viewProjMat, 0);
  uniformData.set(cameraPos, 16); 
  uniformData.set([params.targetX, params.targetY, params.targetZ, params.gaitStyle], 20);
  const isGameMode = options.workspaceMode === 'game' ? 1.0 : 0.0;
  uniformData.set([params.duration, params.stepHeight, params.playbackTime, isGameMode], 24);
  uniformData.set([gameState.position[0], gameState.position[1], gameState.position[2], gameState.yaw], 28);
  uniformData.set([params.strideWidth, params.armSwing, params.hipBounce, params.liftHeight], 32);
  
  device.queue.writeBuffer(uniformBuffer, 0, uniformData);

  const commandEncoder = device.createCommandEncoder();

  // 2. Compute Pass 
  const passEncoder = commandEncoder.beginComputePass();
  if (options.workspaceMode === 'biped' || options.workspaceMode === 'game') {
    passEncoder.setPipeline(solverBipedPipeline);
  } else {
    passEncoder.setPipeline(pipeline);
  }
  passEncoder.setBindGroup(0, bindGroup);
  passEncoder.dispatchWorkgroups(Math.ceil(TIME_STEPS / 64));
  passEncoder.end();

  // 3. Render Pass
  const canvasTexture = context.getCurrentTexture();
  const renderPass = commandEncoder.beginRenderPass({
    colorAttachments: [{
      view: canvasTexture.createView(),
      clearValue: { r: 0.05, g: 0.05, b: 0.06, a: 1.0 },
      loadOp: 'clear', storeOp: 'store',
    }],
    depthStencilAttachment: {
      view: depthTexture.createView(),
      depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store',
    }
  });

  if (options.showGrid) {
    renderPass.setPipeline(gridPipeline);
    renderPass.setBindGroup(0, renderBindGroup);
    renderPass.draw(6); 
  }

  if (options.showTrail) {
    if (options.workspaceMode === 'biped' || options.workspaceMode === 'game') {
      renderPass.setPipeline(renderBipedPipeline);
      renderPass.setBindGroup(0, renderBindGroup);
      renderPass.draw(TIME_STEPS * 14 * 2); 
    } else {
      renderPass.setPipeline(renderPipeline);
      renderPass.setBindGroup(0, renderBindGroup);
      renderPass.draw(TIME_STEPS * 3 * 2); 
    }
  }

  if (options.showCharacter) {
    if (options.workspaceMode === 'biped' || options.workspaceMode === 'game') {
        renderPass.setPipeline(characterBipedPipeline);
        renderPass.setBindGroup(0, renderBindGroup);
        renderPass.setVertexBuffer(0, cubeVertexBuffer);
        // UPDATED: Massive instance count for detailed anatomy (Bones, Deep Muscles, Superficial Muscles)
        renderPass.draw(36, 2000); 
    } else {
        renderPass.setPipeline(characterPipeline);
        renderPass.setBindGroup(0, renderBindGroup);
        renderPass.setVertexBuffer(0, cubeVertexBuffer);
        renderPass.draw(36, 8); 
    }
  }

  renderPass.end();
  device.queue.submit([commandEncoder.finish()]);
}
