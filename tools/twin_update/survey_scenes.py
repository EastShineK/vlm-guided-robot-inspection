"""Author industrial Isaac Sim layouts and intervention props for the survey."""

from pxr import Gf, UsdGeom, UsdLux, UsdShade


class Layout:
    def __init__(self, stage):
        self.stage = stage
        self.materials = {}

    def paint(self, prim, color, metallic=0.0, roughness=0.55):
        key = (tuple(color), metallic, roughness)
        if key not in self.materials:
            path = f"/World/Materials/paint_{len(self.materials)}"
            material = UsdShade.Material.Define(self.stage, path)
            shader = UsdShade.Shader.Define(self.stage, path + "/Surface")
            from pxr import Sdf

            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
            shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            self.materials[key] = material
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(self.materials[key])

    def piece(self, path, center, size, color, kind="box", metallic=0.0):
        if kind == "box":
            shape = UsdGeom.Cube.Define(self.stage, path)
            shape.CreateSizeAttr(1.0)
        else:
            primitive = {"cylinder": UsdGeom.Cylinder, "cone": UsdGeom.Cone}[kind]
            shape = primitive.Define(self.stage, path)
            shape.CreateRadiusAttr(.5)
            shape.CreateHeightAttr(1.)
            shape.CreateAxisAttr("Z")
        shape.AddTranslateOp().Set(Gf.Vec3d(*center))
        shape.AddScaleOp().Set(Gf.Vec3f(*size))
        self.paint(shape.GetPrim(), color, metallic, .34 if metallic else .60)
        return shape

    def room(self, scene):
        self.piece("/World/Floor", (0, 0, -.08), (11.2, 9.4, .16), scene["floor"])
        for i, (center, size) in enumerate([
            ((-5.6, 0, 1.75), (.14, 9.5, 3.5)), ((5.6, 0, 1.75), (.14, 9.5, 3.5)),
            ((0, -4.7, 1.75), (11.3, .14, 3.5)), ((0, 4.7, 1.75), (11.3, .14, 3.5)),
        ]):
            self.piece(f"/World/Wall_{i}", center, size, scene["wall"])
        for i, y in enumerate((-4.54, 4.54)):
            self.piece(f"/World/WallGuard_{i}", (0, y, .25), (11.1, .12, .28), (.21, .23, .24))
        for i, x in enumerate((-3.8, 3.8)):
            self.piece(f"/World/Lane_{i}", (x, 0, .003), (.075, 8.94, .006), (.76, .54, .12))
        self.furniture(scene["layout"])
        ambient = UsdLux.DomeLight.Define(self.stage, "/World/Ambient")
        ambient.CreateIntensityAttr(260.)
        ambient.CreateColorAttr(Gf.Vec3f(*scene["light"]))
        for i, y in enumerate((-2.8, 2.8)):
            light = UsdLux.RectLight.Define(self.stage, f"/World/Overhead_{i}")
            light.CreateWidthAttr(4.4)
            light.CreateHeightAttr(1.0)
            light.CreateIntensityAttr(2800.)
            light.CreateColorAttr(Gf.Vec3f(*scene["light"]))
            light.AddTranslateOp().Set(Gf.Vec3d(0, y, 3.25))

    def furniture(self, kind):
        steel, composite, stripe = (.18, .24, .31), (.41, .32, .24), (.77, .22, .09)
        for row, y in enumerate((-3.65, 3.65)):
            for col, x in enumerate((-3.55, 0., 3.55)):
                path = f"/World/Furniture_{row}_{col}"
                if kind == "loading_lanes":
                    self.piece(path, (x, y, .46), (1.70, .63, .92), steel)
                    for i in range(3):
                        self.piece(f"{path}_mark_{i}", (x + (i-1)*.44, y - .33, .55), (.28, .025, .31), stripe)
                else:
                    levels = {"racks": (.28, .93, 1.60, 2.25), "benches": (.24, .94),
                              "packing_cells": (.33, 1.05, 1.75)}[kind]
                    for i, dx in enumerate((-.86, .86)):
                        for j, dy in enumerate((-.29, .29)):
                            self.piece(f"{path}_post_{i}_{j}", (x+dx, y+dy, (levels[-1]+.15)/2),
                                       (.075, .075, levels[-1]+.15), steel)
                    for i, z in enumerate(levels):
                        self.piece(f"{path}_deck_{i}", (x, y, z), (1.82, .69, .085), composite)
                        for j in range(2):
                            self.piece(f"{path}_supply_{i}_{j}", (x+(j-.5)*.58, y, z+.21),
                                       (.44, .42, .32), steel if (col+i+j)%2 else stripe)

    def prop(self, path, center, object_spec):
        x, y, z = object_spec["size"]
        color = tuple(object_spec["color"])
        metal = object_spec.get("metallic", 0.)
        dark, pale = tuple(c*.48 for c in color), (.80, .78, .67)
        parent = UsdGeom.Xform.Define(self.stage, path)
        parent.AddTranslateOp().Set(Gf.Vec3d(*center))
        index = 0

        def part(at, size, shade=color, kind="box"):
            nonlocal index
            self.piece(f"{path}/part_{index}", (at[0]*x, at[1]*y, at[2]*z),
                       (size[0]*x, size[1]*y, size[2]*z), shade, kind, metal)
            index += 1

        shape = object_spec["shape"]
        if shape in ("carton", "cabinet", "bundle"):
            part((0, 0, .5), (1, 1, 1))
            if shape == "cabinet":
                for height in (.25, .50, .75):
                    part((0, -.51, height), (.63, .04, .06), dark)
            else:
                for offset in (-.23, .23):
                    part((offset, 0, 1.002), (.095, 1.0, .006), pale)
                    part((offset, -.501, .50), (.095, .006, 1.), pale)
        elif shape in ("drum", "cylinder", "spool"):
            part((0, 0, .50), (.82, .82, .88), color, "cylinder")
            for height in (.09, .88):
                part((0, 0, height), (1., 1., .11), dark if shape == "spool" else color, "cylinder")
            if shape == "cylinder":
                part((0, 0, .97), (.35, .35, .06), pale, "cylinder")
        elif shape == "cone":
            part((0, 0, .035), (1, 1, .07), dark)
            part((0, 0, .54), (.86, .86, .92), color, "cone")
            part((0, 0, .47), (.52, .52, .07), pale, "cylinder")
        elif shape == "pallet":
            for off in (-.37, 0., .37):
                part((0, off, .35), (1., .14, .70), dark)
            for off in (-.42, -.21, 0., .21, .42):
                part((off, 0, .84), (.15, 1., .32))
        else:
            gauge = .045 if shape in ("basket", "ladder") else .09
            for u in (-.46, .46):
                for v in (-.46, .46):
                    part((u, v, .5), (gauge, gauge, 1.), dark)
            for h in {"tote": (.08,), "hopper": (.10,), "basket": (.08,), "cart": (.20, .74),
                      "stool": (.93,), "ladder": (.24, .40, .56, .72, .88)}[shape]:
                part((0, 0, h), (1., .28 if shape == "ladder" else 1., .07))
            if shape in ("tote", "hopper", "basket"):
                levels = (.91, .65, .43, .24) if shape == "basket" else (.93, .65, .40, .20)
                thickness = gauge if shape == "basket" else .24
                for height in levels:
                    for side in (-.46, .46):
                        part((side, 0, height), (gauge, 1., thickness))
                        part((0, side, height), (1., gauge, thickness))
            if shape == "cart":
                for u in (-.45, .45):
                    for v in (-.43, .43):
                        part((u, v, .075), (.12, .18, .15), dark, "cylinder")
        return parent
