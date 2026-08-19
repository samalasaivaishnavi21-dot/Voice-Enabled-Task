import { Router, type IRouter } from "express";
import healthRouter from "./health";
import voiceRagRouter from "./voice-rag";

const router: IRouter = Router();

router.use(healthRouter);
router.use(voiceRagRouter);

export default router;
