// Re-check after driver or Chromium updates: probe W H EW EH. Exports a W x H surface via VA-API and imports it like Chromium
// does (one image, object 0 only) at extent EW x EH. Build: gcc probe.c -o probe -lva -lva-drm -lvulkan; needs NVD_LINEAR=1.
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <va/va.h>
#include <va/va_drm.h>
#include <va/va_drmcommon.h>
#include <vulkan/vulkan.h>
#define VK(x) do { VkResult r_ = (x); if (r_) { printf("vk error %d at line %d\n", r_, __LINE__); exit(1); } } while (0)
#define VA(x) do { VAStatus r_ = (x); if (r_) { printf("va error %s at line %d\n", vaErrorStr(r_), __LINE__); exit(1); } } while (0)
static uint32_t mem_type(VkPhysicalDevice pd, uint32_t bits, VkMemoryPropertyFlags f) {
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) if ((bits >> i & 1) && (mp.memoryTypes[i].propertyFlags & f) == f) return i;
    printf("no memory type\n"); exit(1);
}
int main(int argc, char **argv) {
    int w = atoi(argv[1]), h = atoi(argv[2]), ew = atoi(argv[3]), eh = atoi(argv[4]);
    int drm = open("/dev/dri/renderD128", O_RDWR);
    VADisplay dpy = vaGetDisplayDRM(drm); int maj, min;
    vaSetInfoCallback(dpy, NULL, NULL);
    VA(vaInitialize(dpy, &maj, &min));
    VASurfaceAttrib at = {.type = VASurfaceAttribPixelFormat, .flags = VA_SURFACE_ATTRIB_SETTABLE, .value = {.type = VAGenericValueTypeInteger, .value.i = VA_FOURCC_NV12}};
    VASurfaceID s; VA(vaCreateSurfaces(dpy, VA_RT_FORMAT_YUV420, w, h, &s, 1, &at, 1));
    VADRMPRIMESurfaceDescriptor d;
    VA(vaExportSurfaceHandle(dpy, s, VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2, VA_EXPORT_SURFACE_READ_ONLY | VA_EXPORT_SURFACE_SEPARATE_LAYERS, &d));
    printf("surface %dx%d desc %ux%u objects %u size %u mod 0x%llx | Y off %u pitch %u | UV obj %u off %u pitch %u\n", w, h, d.width, d.height, d.num_objects,
           d.objects[0].size, (unsigned long long) d.objects[0].drm_format_modifier, d.layers[0].offset[0], d.layers[0].pitch[0], d.layers[1].object_index[0], d.layers[1].offset[0], d.layers[1].pitch[0]);

    VkApplicationInfo ai = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_2};
    VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai};
    VkInstance in; VK(vkCreateInstance(&ici, NULL, &in));
    uint32_t n = 1; VkPhysicalDevice pd; vkEnumeratePhysicalDevices(in, &n, &pd);
    float prio = 1;
    VkDeviceQueueCreateInfo qci = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1, .pQueuePriorities = &prio};
    const char *ext[] = {"VK_KHR_external_memory_fd", "VK_EXT_external_memory_dma_buf", "VK_EXT_image_drm_format_modifier"};
    VkDeviceCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci, .enabledExtensionCount = 3, .ppEnabledExtensionNames = ext};
    VkDevice dev; VK(vkCreateDevice(pd, &dci, NULL, &dev));
    VkQueue q; vkGetDeviceQueue(dev, 0, 0, &q);

    VkSubresourceLayout pl[2] = {{.offset = d.layers[0].offset[0], .rowPitch = d.layers[0].pitch[0]}, {.offset = d.layers[1].offset[0], .rowPitch = d.layers[1].pitch[0]}};
    VkImageDrmFormatModifierExplicitCreateInfoEXT mi = {.sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT, .drmFormatModifier = d.objects[0].drm_format_modifier, .drmFormatModifierPlaneCount = 2, .pPlaneLayouts = pl};
    VkExternalMemoryImageCreateInfo em = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, .pNext = &mi, .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
    VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .pNext = &em, .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM, .extent = {ew, eh, 1}, .mipLevels = 1, .arrayLayers = 1,
                            .samples = 1, .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT, .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
    VkImage img; VK(vkCreateImage(dev, &ci, NULL, &img));
    VkMemoryRequirements mr; vkGetImageMemoryRequirements(dev, img, &mr);
    VkMemoryDedicatedAllocateInfo ded = {.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, .image = img};
    VkImportMemoryFdInfoKHR imp = {.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, .pNext = &ded, .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, .fd = dup(d.objects[0].fd)};
    VkMemoryAllocateInfo mai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &imp, .allocationSize = mr.size, .memoryTypeIndex = mem_type(pd, mr.memoryTypeBits, 0)};
    VkDeviceMemory mem; VkResult ar = vkAllocateMemory(dev, &mai, NULL, &mem);
    printf("image %dx%d requires %llu (object %u) alloc %d\n", ew, eh, (unsigned long long) mr.size, d.objects[0].size, ar);
    if (ar) return 1;
    VK(vkBindImageMemory(dev, img, mem, 0));

    size_t ysz = (size_t) ew * eh, uvsz = (size_t) (ew / 2) * (eh / 2) * 2;
    VkBufferCreateInfo bci = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = ysz + uvsz + 16, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VkBuffer buf; VK(vkCreateBuffer(dev, &bci, NULL, &buf));
    VkMemoryRequirements br; vkGetBufferMemoryRequirements(dev, buf, &br);
    VkMemoryAllocateInfo bai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = br.size, .memoryTypeIndex = mem_type(pd, br.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
    VkDeviceMemory bm; VK(vkAllocateMemory(dev, &bai, NULL, &bm)); VK(vkBindBufferMemory(dev, buf, bm, 0));
    VkCommandPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    VkCommandPool pool; VK(vkCreateCommandPool(dev, &pci, NULL, &pool));
    VkCommandBufferAllocateInfo cai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .commandBufferCount = 1};
    VkCommandBuffer cb; VK(vkAllocateCommandBuffers(dev, &cai, &cb));
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK(vkBeginCommandBuffer(cb, &bi));
    VkImageMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT, .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                              .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b);
    VkBufferImageCopy c[2] = {{.bufferOffset = 0, .imageSubresource = {VK_IMAGE_ASPECT_PLANE_0_BIT, 0, 0, 1}, .imageExtent = {ew, eh, 1}},
                              {.bufferOffset = (ysz + 15) & ~(size_t) 15, .imageSubresource = {VK_IMAGE_ASPECT_PLANE_1_BIT, 0, 0, 1}, .imageExtent = {ew / 2, eh / 2, 1}}};
    vkCmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 2, c);
    VK(vkEndCommandBuffer(cb));
    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb};
    VK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE)); VK(vkQueueWaitIdle(q));
    unsigned char *p; VK(vkMapMemory(dev, bm, 0, VK_WHOLE_SIZE, 0, (void **) &p));

    const char *diag = getenv("NVD_DIAG");
    for (int plane = 0; plane < 2; plane++) {
        const unsigned char *src = p + (plane ? (ysz + 15) & ~(size_t) 15 : 0);
        int rows = plane ? eh / 2 : eh, wb = ew;
        long bad = 0; int x0 = 1 << 30, x1 = -1, y0 = 1 << 30, y1 = -1; int hist[256] = {0}; long ex_at = -1; int ex_got = 0, ex_want = 0;
        for (int y = 0; y < rows; y++) for (int x = 0; x < wb; x++) {
            int got = src[(size_t) y * wb + x];
            int want = !diag ? (plane ? 128 : 16) : diag[0] == 'x' ? (x >> 6) & 255 : diag[0] == 'y' ? (y >> 3) & 255 : 100 + plane;
            if (got != want) { bad++; hist[got]++; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; if (ex_at < 0) { ex_at = (long) y * wb + x; ex_got = got; ex_want = want; } }
        }
        if (!bad) { printf("  plane%d OK (%dx%d bytes)\n", plane, wb, rows); continue; }
        printf("  plane%d WRONG %ld bytes, x %d..%d y %d..%d of %dx%d; first at (%ld,%ld) got %d want %d; values:", plane, bad, x0, x1, y0, y1, wb, rows, ex_at % wb, ex_at / wb, ex_got, ex_want);
        int shown = 0; for (int v = 0; v < 256 && shown < 8; v++) if (hist[v]) { printf(" %d(%d)", v, hist[v]); shown++; }
        printf("\n");
    }
    return 0;
}
